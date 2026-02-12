import whisperx
import torch
import time
import logging
import gc
# --- 强力修复补丁开始 ---
try:
    from omegaconf.listconfig import ListConfig
    from omegaconf.dictconfig import DictConfig
    from omegaconf.base import ContainerMetadata, Node
    import inspect
    torch.serialization.add_safe_globals([ListConfig, DictConfig, ContainerMetadata, Node])
except Exception:
    pass

_original_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    try:
        sig = inspect.signature(_original_torch_load)
        if "weights_only" in sig.parameters:
            kwargs["weights_only"] = False
    except Exception:
        pass
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load

try:
    from omegaconf.listconfig import ListConfig
    from omegaconf.dictconfig import DictConfig
    torch.serialization.add_safe_globals([ListConfig, DictConfig])
except Exception:
    pass
# --- 强力修复补丁结束 ---
# 设置简单的日志格式，适配你的函数
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局变量 (由你的函数使用)
whisper_model = None


# --- 你提供的加载模型函数 ---
def load_whisper_model(model_name: str = 'large-v3', download_root='models/ASR/whisper', device='auto'):
    """
    加载 WhisperX 模型到全局变量中。
    """
    if model_name == 'large':
        model_name = 'large-v3'

    global whisper_model
    if whisper_model is not None:
        return

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 设置计算精度：GPU用float16，CPU用int8
    compute_type = "float16" if device == "cuda" else "int8"

    logger.info(f'Loading WhisperX model: {model_name} on {device} ({compute_type})')
    t_start = time.time()

    # 注意：这里添加了 compute_type 参数，这对 WhisperX 的性能很重要
    whisper_model = whisperx.load_model(
        model_name,
        device=device,
        # compute_type=compute_type,
        download_root=download_root
    )
    logger.info(f'Loaded WhisperX model: {model_name} in {time.time() - t_start:.2f}s')


# --- 新增：转录并提取文本的函数 ---
def transcribe_mp3_to_text(audio_path: str, batch_size: int = 16, align_output: bool = True):
    """
    加载 MP3，使用全局模型转录，并可选地进行对齐。
    """
    global whisper_model

    # 1. 确保模型已加载
    load_whisper_model()

    # 确定设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 2. 加载音频文件 (WhisperX 会自动处理 MP3 解码)
    logger.info(f"Loading audio file: {audio_path}")
    try:
        audio = whisperx.load_audio(audio_path)
    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        return None

    # 3. 执行转录 (Transcribe)
    logger.info("Starting transcription...")
    # whisper_model 是全局变量，是一个 WhisperX 管道对象
    result = whisper_model.transcribe(audio, batch_size=batch_size)

    if not align_output:
        return result["segments"]

    # 4. (可选) 执行对齐 (Alignment) - WhisperX 的核心优势
    # 这会让时间戳更精准
    logger.info("Aligning output...")
    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device
        )

        result_aligned = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            device,
            return_char_alignments=False
        )

        # 清理对齐模型以释放显存
        del model_a
        torch.cuda.empty_cache()
        gc.collect()

        return result_aligned["segments"]

    except Exception as e:
        logger.warning(f"Alignment failed, returning raw transcription: {e}")
        return result["segments"]


# --- 使用示例 ---
if __name__ == "__main__":
    # 替换为你的 MP3 文件路径
    mp3_file =  "/mnt/c/D_pan/download/finance freedom/孙 雨 晨/new 孙宇晨：财务自由革命之路文字和语音版/1~50/001【马东推荐】我心生羡慕嫉妒恨[售后：VX：yxs6294].mp3"

    import os

    if not os.path.exists(mp3_file):
        logger.warning(f"找不到文件 {mp3_file}，请修改代码中的路径。")
    else:
        # 执行转录
        segments = transcribe_mp3_to_text(mp3_file)

        # 打印结果
        if segments:
            print("\n--- 转录结果 ---")
            full_text = ""
            for segment in segments:
                start = segment.get('start', 0)
                end = segment.get('end', 0)
                text = segment.get('text', '').strip()
                print(f"[{start:.2f}s -> {end:.2f}s]: {text}")
                full_text += text + " "

            print("\n--- 全文 ---")
            print(full_text)