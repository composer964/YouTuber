import os
import re
import glob
import shutil
from typing import Iterable, List, Dict, Optional, Union

from loguru import logger
import yt_dlp


# ========= 代理设置（按需开启） =========
os.environ.setdefault("http_proxy", "http://127.0.0.1:7890")
os.environ.setdefault("https_proxy", "http://127.0.0.1:7890")


def sanitize_title(title: str) -> str:
    title = re.sub(r"[^\w\u4e00-\u9fff \d_-]", "", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def get_output_folder(info: Dict, root_folder: str) -> Optional[str]:
    title = sanitize_title(info.get("title", "Unknown Title"))
    uploader = sanitize_title(info.get("uploader") or info.get("channel") or "Unknown Uploader")
    upload_date = info.get("upload_date") or "Unknown"
    if upload_date == "Unknown":
        return None
    return os.path.join(root_folder, uploader, f"{upload_date} {title}")


def already_downloaded(output_folder: str) -> bool:
    if not os.path.isdir(output_folder):
        return False
    files = glob.glob(os.path.join(output_folder, "download.*"))
    return any(os.path.isfile(f) and os.path.getsize(f) > 0 for f in files)


def ensure_dependencies_hint() -> None:
    if shutil.which("ffmpeg") is None:
        logger.warning("未检测到 ffmpeg，合并音视频可能失败。建议安装 ffmpeg 并加入 PATH。")


def build_ydl_opts(
    output_folder: str,
    max_height: int = 1080,
    container: str = "mkv",
    audio_lang: str = "en",
) -> Dict:
    """
    audio_lang:
      - "en" / "en-US" / "zh-Hans" / "ja" ...
    """

    # ✅ 优先：最好画面 + 指定语言音频（排除 -drc）
    # ✅ 回退：最好画面 + 任意语言最好音频（排除 -drc）
    # ✅ 再回退：best（避免无可用格式）
    fmt = (
        f"bv*[height<={max_height}]+ba[language^={audio_lang}][format_id!$=-drc]"
        f"/bv*[height<={max_height}]+ba[format_id!$=-drc]"
        f"/b"
    )

    return {
        "format": fmt,
        "merge_output_format": container,
        "outtmpl": os.path.join(output_folder, "download.%(ext)s"),

        "writeinfojson": True,
        "writethumbnail": True,

        "retries": 10,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 8,

        "ignoreerrors": False,
        "quiet": False,
        "no_warnings": False,

        # 这个参数可选：让 extractor 自己也尽量偏向某语言的元数据/字幕等（不是音轨强制）
        # 社区常见用法：--extractor-args "youtube:lang=en"
        # :contentReference[oaicite:1]{index=1}
        "extractor_args": {
    "youtube": {
        "lang": [audio_lang],
        # ✅ 关键：优先用不需要 PO Token 的 client
        "player_client": ["tv", "tv_embedded", "web_embedded", "default"],
    }
},

    }


def iter_video_infos(urls: Union[str, List[str]], num_videos: int = 5) -> Iterable[Dict]:
    if isinstance(urls, str):
        urls = [urls]

    extract_opts = {
        "skip_download": True,
        "quiet": True,
        "ignoreerrors": True,
        "playlistend": num_videos,
    }

    with yt_dlp.YoutubeDL(extract_opts) as ydl:
        for u in urls:
            result = ydl.extract_info(u, download=False)
            if not result:
                continue

            if "entries" in result and result["entries"]:
                for e in result["entries"]:
                    if e:
                        yield e
            else:
                yield result


def download_one(
    info: Dict,
    root_folder: str,
    resolution: str = "1080p",
    container: str = "mkv",
    audio_lang: str = "en",
) -> Optional[str]:
    output_folder = get_output_folder(info, root_folder)
    if not output_folder:
        logger.warning("该视频缺少 upload_date，跳过：{}", info.get("webpage_url"))
        return None

    os.makedirs(output_folder, exist_ok=True)

    if already_downloaded(output_folder):
        logger.info("已存在 download.*，跳过：{}", output_folder)
        return output_folder

    max_height = int(resolution.replace("p", "").strip())
    ydl_opts = build_ydl_opts(output_folder, max_height=max_height, container=container, audio_lang=audio_lang)

    url = info.get("webpage_url") or info.get("original_url")
    if not url:
        logger.warning("缺少 webpage_url，跳过：{}", info)
        return None

    logger.info("开始下载：{} | audio_lang={}", url, audio_lang)
    logger.info("format: {}", ydl_opts["format"])

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    logger.success("下载完成：{}", output_folder)
    return output_folder


def download_from_url(
    urls: Union[str, List[str]],
    root_folder: str,
    resolution: str = "1080p",
    num_videos: int = 5,
    container: str = "mkv",
    audio_lang: str = "en",
):
    ensure_dependencies_hint()

    for info in iter_video_infos(urls, num_videos=num_videos):
        try:
            download_one(
                info,
                root_folder=root_folder,
                resolution=resolution,
                container=container,
                audio_lang=audio_lang,
            )
        except Exception as e:
            logger.exception("下载失败：{} | {}", info.get("webpage_url"), e)


if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=lFFZhAIrvcc"
    folder_path = "videos_bestf111"

    # ✅ 强制英语音轨
    download_from_url(
        urls=url,
        root_folder=folder_path,
        resolution="1080p",
        num_videos=5,
        container="mkv",
        audio_lang="en",
    )

    # 想下载中文就改成：
    # audio_lang="zh" 或 "zh-Hans"（以 -F 显示为准）
