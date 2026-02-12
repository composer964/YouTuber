import os
import time
import glob
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import torch
import torchaudio
from loguru import logger

from demucs.pretrained import get_model
from demucs.apply import apply_model
from demucs.separate import load_track


# =========================
# 全局配置
# =========================
AUTO_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 代理（按需启用）
os.environ.setdefault("http_proxy", "http://127.0.0.1:7890")
os.environ.setdefault("https_proxy", "http://127.0.0.1:7890")

# 存储模型实例和对应的模型名称，防止切换模型名称时不更新
_SEPARATOR_MODEL = None
_CURRENT_MODEL_NAME = None


def load_demucs_model(model_name: str = "htdemucs_ft", device: str = "auto"):
    """
    加载并缓存 demucs 模型
    """
    global _SEPARATOR_MODEL, _CURRENT_MODEL_NAME

    if _SEPARATOR_MODEL is not None and _CURRENT_MODEL_NAME == model_name:
        return _SEPARATOR_MODEL

    target_device = AUTO_DEVICE if device == "auto" else torch.device(device)
    logger.info(f"Loading Demucs model: {model_name} on {target_device}")

    model = get_model(name=model_name)
    model.to(target_device)
    model.eval()

    _SEPARATOR_MODEL = model
    _CURRENT_MODEL_NAME = model_name
    return model


def find_download_media(folder: Path) -> Optional[Path]:
    """
    找到 folder 下的 download.* 文件（不管 mp4/mkv/webm）
    如果存在多个，默认选体积最大的那个
    """
    candidates = list(folder.glob("download.*"))
    # 排除 info/thumbnails/json 之类
    candidates = [
        p for p in candidates
        if p.is_file() and p.suffix.lower() not in {".json", ".jpg", ".jpeg", ".png", ".webp"}
    ]

    if not candidates:
        return None

    # 取体积最大的文件（通常是码率更高的那个）
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def extract_audio_from_media(folder: Path, media_path: Path) -> bool:
    """
    从 download.* 提取音频到 audio.wav
    """
    audio_path = folder / "audio.wav"
    if audio_path.exists():
        return True

    if shutil.which("ffmpeg") is None:
        logger.error("ffmpeg not found in PATH. Please install ffmpeg first.")
        return False

    logger.info(f"Extracting audio: {media_path}")

    # 说明：
    # - 不建议写死 44100（会有重采样损失），YouTube 很多是 48000
    # - demucs load_track 会自动重采样到 model.samplerate
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-i", str(media_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "48000",
        "-ac", "2",
        str(audio_path)
    ]

    try:
        subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError:
        logger.error(f"FFmpeg failed: {media_path}")
        return False


def separate_audio(
    folder: Path,
    model_name: str = "htdemucs_ft",
    device: str = "auto",
    shifts: int = 1,
    segment: Optional[int] = None,
):
    """
    分离 folder/audio.wav -> vocals + instruments
    """
    audio_path = folder / "audio.wav"
    vocals_out = folder / "audio_vocals.wav"
    instr_out = folder / "audio_instruments.wav"

    if not audio_path.exists():
        logger.warning(f"Audio file not found: {audio_path}")
        return

    if vocals_out.exists() and instr_out.exists():
        logger.info(f"Already separated: {folder}")
        return

    model = load_demucs_model(model_name, device)
    target_device = next(model.parameters()).device

    logger.info(f"Separating audio: {folder} | Model: {model_name}")
    t0 = time.time()

    try:
        # load_track 会自动处理重采样到 model.samplerate
        wav = load_track(str(audio_path), model.audio_channels, model.samplerate).to(target_device)

        with torch.no_grad():
            apply_kwargs = dict(shifts=max(1, shifts), device=target_device)
            if segment is not None:
                apply_kwargs["segment"] = segment  # 显存不够时可降低 segment

            sources = apply_model(model, wav[None], **apply_kwargs)[0]  # [sources, channels, time]

        sources_dict = {name: sources[idx] for idx, name in enumerate(model.sources)}

        if "vocals" not in sources_dict:
            logger.error("Model does not have a 'vocals' stem.")
            return

        vocals = sources_dict["vocals"]
        instruments = torch.zeros_like(vocals)
        for name, src in sources_dict.items():
            if name != "vocals":
                instruments += src

        logger.info(f"Saving stems to {folder}...")
        torchaudio.save(str(vocals_out), vocals.cpu().clamp(-1.0, 1.0), model.samplerate)
        torchaudio.save(str(instr_out), instruments.cpu().clamp(-1.0, 1.0), model.samplerate)

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            logger.error(f"OOM for {folder}. Try reducing shifts/segment or use CPU.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            logger.error(f"Runtime error separating {folder}: {e}")
    except Exception as e:
        logger.error(f"Unknown error separating {folder}: {e}")
    finally:
        # ✅ 释放本次分离产生的大张量
        del wav, sources, sources_dict, vocals, instruments
        release_cuda()
    logger.info(f"Done in {time.time() - t0:.2f}s")


def separate_all_audio_under_folder(
    root_folder: str,
    model_name: str = "htdemucs_ft",
    device: str = "auto",
    shifts: int = 1,
    segment: Optional[int] = None,
):
    """
    递归处理 root_folder 下所有子目录：
    ✅ 只要有 download.* 就会提取音频并做分离
    """
    root = Path(root_folder)
    if not root.exists():
        logger.error(f"Root folder does not exist: {root}")
        return

    logger.info(f"Start processing root: {root}")

    count = 0
    from itertools import chain

    for subdir in chain([root], root.rglob("*")):
        if not subdir.is_dir():
            continue

        media_path = find_download_media(subdir)
        if not media_path:
            continue  # 该目录没有 download.*，跳过

        # 提取 audio.wav
        if not extract_audio_from_media(subdir, media_path):
            continue

        # demucs 分离
        separate_audio(
            folder=subdir,
            model_name=model_name,
            device=device,
            shifts=shifts,
            segment=segment,
        )
        count += 1

    logger.info(f"All done! Processed {count} folders.")

import gc
import torch

def release_cuda():
    """尽可能把没用的显存缓存还给 CUDA allocator（nvidia-smi 未必立刻下降，但可用显存会回来）"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()  # 多进程/反复加载模型时更有用

def unload_demucs_model():
    """彻底卸载全局缓存的 demucs 模型"""
    global _SEPARATOR_MODEL, _CURRENT_MODEL_NAME
    if _SEPARATOR_MODEL is None:
        return

    m = _SEPARATOR_MODEL
    _SEPARATOR_MODEL = None
    _CURRENT_MODEL_NAME = None

    try:
        m.to("cpu")  # 先搬回 CPU，有助于释放 VRAM
    except Exception:
        pass

    del m
    release_cuda()

if __name__ == "__main__":
    root = r"videos_bestf111/Ironvayne/20260115 What 30 Days of Wall Sits Actually Does to Your Legs"

    separate_all_audio_under_folder(
        root_folder=root,
        model_name="htdemucs",  # 推荐 htdemucs_ft 或 htdemucs
        shifts=2,               # 1 速度最快；2 稍好一些
        device="auto",
        segment=None,           # 显存不够就设小点，比如 10
    )
