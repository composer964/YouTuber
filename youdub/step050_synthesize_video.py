# -*- coding: utf-8 -*-
"""
Video synthesizer (ffmpeg) + ASS subtitle generator.

重构目标：
1) 所有“字幕样式参数”集中在 AssConfig / AssStyle 里，一眼能改：
   - 中英上下顺序（bilingual_order）
   - 中英文大小（zh_style.fontsize / en_style.fontsize）
   - 颜色（primary / outline_colour / back_colour）
   - 是否描边/描边粗细（outline=0 关闭描边）
   - 是否使用背景框（border_style=3）
2) 逻辑拆分清晰：字幕生成 / ffprobe / ffmpeg 合成互不搅在一起
3) 保持原功能：自动找 download.*，生成 subtitles.ass + video.mp4，支持 audio_mode=combined/original
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import time
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Literal, Iterable

from loguru import logger


AudioMode = Literal["combined", "original"]
BilingualOrder = Literal["ZH_ABOVE_EN", "EN_ABOVE_ZH"]

SUPPORTED_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}

LanguageMode = Literal["both", "zh_only", "en_only"]

# -----------------------------
# ASS helpers
# -----------------------------
def ass_color_from_hex(rgb_hex: str, alpha: int = 0) -> str:
    """
    '#RRGGBB' -> ASS '&HAABBGGRR'
    alpha: 0..255 (0=不透明，255=全透明)
    """
    s = (rgb_hex or "").strip()
    if not s:
        raise ValueError("rgb_hex is empty")
    if s.startswith("#"):
        s = s[1:]
    if len(s) != 6:
        raise ValueError(f"rgb_hex must be like #RRGGBB, got {rgb_hex!r}")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    a = max(0, min(255, int(alpha)))
    return f"&H{a:02X}{b:02X}{g:02X}{r:02X}"


def esc_ass_text(s: str) -> str:
    """ASS 文本转义：避免 {} 被当成 ASS tag。"""
    if not s:
        return ""
    return s.replace("{", "｛").replace("}", "｝")


def format_timestamp_ass(seconds: float) -> str:
    """ASS 时间格式：H:MM:SS.cc (cc=1/100秒)"""
    seconds = max(0.0, float(seconds))
    cs = int(round((seconds - int(seconds)) * 100))
    hours, s = divmod(int(seconds), 3600)
    minutes, s = divmod(s, 60)
    return f"{hours}:{minutes:02}:{s:02}.{cs:02}"


def wrap_en_ass(text: str, width: int) -> str:
    """英文按单词边界换行，ASS 换行用 \\N"""
    if not text:
        return ""
    text = " ".join(text.replace("\n", " ").split())
    return r"\N".join(textwrap.wrap(text, width=max(1, int(width)), break_long_words=False))


def wrap_zh_ass(text: str, width: int, *, drop_end_punct: bool = True) -> str:
    """
    中文按字符硬切换行，ASS 换行用 \\N

    改进点 ✅：
    - 如果“非最后一行”的行末是标点符号，则直接移除该标点（不显示）
    - 仍保留：如果最后一行只有一个标点符号，则省略这一行
    """
    if not text:
        return ""

    width = max(1, int(width))

    text = text.replace("\n", "").strip()
    if not text:
        return ""

    lines = [text[i:i + width] for i in range(0, len(text), width)]

    zh_punctuations = set([
        '，', '。', '！', '？', '；', '：', '、', '…',
        '”', '“', '’', '‘',
        '（', '）', '【', '】', '《', '》', '「', '」', '『', '』',
        '.', ',', '!', '?', ';', ':'
    ])

    def strip_trailing_punct(s: str) -> str:
        s = s.rstrip()
        # 只去掉行尾连续标点（比如 "！！"、"……"），但避免删成空行
        while len(s) > 0 and s[-1] in zh_punctuations:
            s = s[:-1].rstrip()
        return s

    if drop_end_punct:
        # ✅ 新需求：每一行中文如果以标点结尾，都省略该标点（包括最后一行）
        new_lines = []
        for ln in lines:
            ln = strip_trailing_punct(ln)
            if ln:  # 可能整行都被删空了（比如只有一个 "。"），直接跳过
                new_lines.append(ln)
        lines = new_lines

    while lines and lines[-1].strip() and all(ch in zh_punctuations for ch in lines[-1].strip()):
        lines.pop()


    return r"\N".join(lines)



def split_text_by_punctuation(
    segments: List[Dict],
    punctuations: Optional[Iterable[str]] = None,
    min_len: int = 5,
) -> List[Dict]:
    """
    把中文 translation 按标点切句，并根据字符长度均分时间。
    ⚠️ 切句会让英文 text 在每个子句里重复（不推荐用于严格双语对齐）
    """
    if punctuations is None:
        punctuations = ['，', '；', '：', '。', '？', '！', '\n', '”']
    punct_set = set(punctuations)

    def is_punctuation(ch: str) -> bool:
        return ch in punct_set

    output: List[Dict] = []
    for item in segments:
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        text_zh = item.get("translation", "") or ""
        text_en = item.get("text", "") or ""
        speaker = item.get("speaker", "SPEAKER_00")

        if not text_zh:
            output.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text_en,
                "translation": text_zh,
                "speaker": speaker,
            })
            continue

        duration = max(0.001, end - start)
        duration_per_char = duration / max(1, len(text_zh))

        sentence_start = 0
        for i, ch in enumerate(text_zh):
            is_last_char = (i == len(text_zh) - 1)

            if (not is_punctuation(ch)) and (not is_last_char):
                continue

            if (i - sentence_start) < min_len and not is_last_char:
                continue

            if (i < len(text_zh) - 1) and is_punctuation(text_zh[i + 1]):
                continue

            sentence = text_zh[sentence_start:i + 1].strip()
            if not sentence:
                sentence_start = i + 1
                continue

            sentence_end = start + duration_per_char * len(sentence)
            sentence_end = min(sentence_end, end)

            output.append({
                "start": round(start, 3),
                "end": round(sentence_end, 3),
                "text": text_en,
                "translation": sentence,
                "speaker": speaker,
            })

            start = sentence_end
            sentence_start = i + 1

    return output


@dataclass
class AssStyle:
    """
    一个 ASS Style 行（可直接映射到 [V4+ Styles] 的 Style: 行）。

    常改字段：
      - fontname / fontsize
      - primary（文字颜色）
      - outline_colour（描边颜色）
      - back_colour（阴影/框背景颜色，取决于 border_style）
      - outline（描边粗细；设 0 表示无描边）
      - border_style（1=描边模式；3=背景框模式）
    """
    name: str
    fontname: str
    fontsize: int

    primary: str = "&H00FFFFFF"
    secondary: str = "&H000000FF"
    outline_colour: str = "&H00000000"
    back_colour: str = "&H64000000"

    bold: int = 0
    italic: int = 0
    underline: int = 0
    strikeout: int = 0

    scale_x: int = 100
    scale_y: int = 100
    spacing: int = 0
    angle: int = 0

    border_style: int = 1  # 1=outline+shadow, 3=opaque box
    outline: int = 2
    shadow: int = 0

    alignment: int = 2  # 2=bottom center
    margin_l: int = 40
    margin_r: int = 40
    margin_v: int = 40
    encoding: int = 1

    def to_ass_line(self) -> str:
        return (
            f"Style: {self.name},{self.fontname},{int(self.fontsize)},"
            f"{self.primary},{self.secondary},{self.outline_colour},{self.back_colour},"
            f"{self.bold},{self.italic},{self.underline},{self.strikeout},"
            f"{self.scale_x},{self.scale_y},{self.spacing},{self.angle},"
            f"{self.border_style},{int(self.outline)},{int(self.shadow)},"
            f"{self.alignment},{self.margin_l},{self.margin_r},{self.margin_v},{self.encoding}"
        )


@dataclass
class AssConfig:
    """
    所有字幕可视化参数集中在这里。

    你只需要改：
      - bilingual_order: ZH_ABOVE_EN / EN_ABOVE_ZH
      - zh_style / en_style: fontsize, primary, outline, border_style ...
    """
     # -----------------------------
     # Subtitle position (event-level override)
     # None => keep Dialogue margin=0 (use Style margin)
     # For Alignment=2 (bottom-center): bigger MarginV => subtitles move UP.
     # -----------------------------
    event_margin_l: Optional[int] = None
    event_margin_r: Optional[int] = None
    event_margin_v: Optional[int] = None
     # If set, event_margin_v = round(PlayResY * event_margin_v_ratio)
    event_margin_v_ratio: Optional[float] = None
    play_res_x: int = 1920
    play_res_y: int = 1080
    auto_play_res: bool = False   #
    wrap_style: int = 2
    scaled_border_and_shadow: bool = True

    language_mode: LanguageMode = "both"


    bilingual: bool = True
    bilingual_order: BilingualOrder = "ZH_ABOVE_EN"
    split_for_zh: bool = False  # bilingual=True 时是否对中文按标点切句；zh-only 会自动切

    max_line_char_zh: int = 32
    max_line_char_en: int = 75

    zh_style: AssStyle = field(default_factory=lambda: AssStyle(
        name="ZH",
        fontname="Noto Sans CJK SC",
        fontsize=54,
        primary="&H00FFFFFF",
        outline_colour="&H00000000",
        back_colour="&H64000000",
        outline=3,
        shadow=0,
        alignment=2,
        margin_v=40,
    ))
    en_style: AssStyle = field(default_factory=lambda: AssStyle(
        name="EN",
        fontname="Noto Sans CJK SC",
        fontsize=42,
        primary="&H00FFFFFF",
        outline_colour="&H00000000",
        back_colour="&H64000000",
        outline=3,
        shadow=0,
        alignment=2,
        margin_v=40,
    ))

    @staticmethod
    def preset_for_resolution(
            play_res_x: Optional[int] = None,  # ✅ 改成 Optional
            play_res_y: Optional[int] = None,  # ✅ 改成 Optional
            *,
            bilingual: bool = True,
            bilingual_order: BilingualOrder = "ZH_ABOVE_EN",
            font_zh: str = "Noto Sans CJK SC",
            font_en: str = "Noto Sans CJK SC",
            zh_color: str = "#FFFFFF",
            en_color: str = "#FFFFFF",
            outline_color: str = "#000000",
            back_alpha: int = 100,
            outline_enabled: bool = True,
            outline_px: Optional[int] = None,
            use_box: bool = False,
            margin_v_ratio: float = 0.040,
    ) -> "AssConfig":
        auto = (play_res_x is None) or (play_res_y is None)
        play_res_x = int(play_res_x or 1920)
        play_res_y = int(play_res_y or 1080)

        zh_size = max(36, int(play_res_y * 0.050))
        en_size = max(28, int(zh_size * 0.78))
        outline = outline_px if outline_px is not None else max(2, int(zh_size / 10))
        outline = outline if outline_enabled else 0

        margin_v = max(20, int(play_res_y * margin_v_ratio))
        back_colour = ass_color_from_hex("#000000", alpha=back_alpha)
        border_style = 3 if use_box else 1

        # ✅ 每行字数随“宽度”缩放（以 1920 为基准）
        base_zh = 32
        base_en = 75
        w_ratio = play_res_x / 1920.0
        max_zh = max(12, int(round(base_zh * w_ratio)))
        max_en = max(24, int(round(base_en * w_ratio)))

        cfg = AssConfig(
            play_res_x=play_res_x,
            play_res_y=play_res_y,
            auto_play_res=auto,  # ✅
            bilingual=bilingual,
            bilingual_order=bilingual_order,
            max_line_char_zh=max_zh,  # ✅
            max_line_char_en=max_en,  # ✅
        )
        cfg.zh_style = AssStyle(
            name="ZH",
            fontname=font_zh,
            fontsize=zh_size,
            primary=ass_color_from_hex(zh_color, alpha=0),
            outline_colour=ass_color_from_hex(outline_color, alpha=0),
            back_colour=back_colour,
            border_style=border_style,
            outline=outline,
            shadow=0,
            alignment=2,
            margin_l=40,
            margin_r=40,
            margin_v=margin_v,
        )
        cfg.en_style = AssStyle(
            name="EN",
            fontname=font_en,
            fontsize=en_size,
            primary=ass_color_from_hex(en_color, alpha=0),
            outline_colour=ass_color_from_hex(outline_color, alpha=0),
            back_colour=back_colour,
            border_style=border_style,
            outline=max(0, int(outline * 0.9)),
            shadow=0,
            alignment=2,
            margin_l=40,
            margin_r=40,
            margin_v=margin_v,
        )
        return cfg


def scale_ass_config(template: AssConfig, new_res_x: int, new_res_y: int, *, scale_fonts: bool = True) -> AssConfig:
    cfg = copy.deepcopy(template)
    old_x = max(1, int(cfg.play_res_x))
    old_y = max(1, int(cfg.play_res_y))

    ratio_x = float(new_res_x) / float(old_x)
    ratio_y = float(new_res_y) / float(old_y)
    # ✅ event-level margins also scale with resolution (if set in px)

    if cfg.event_margin_l is not None:
        cfg.event_margin_l = max(0, int(round(cfg.event_margin_l * ratio_x)))

    if cfg.event_margin_r is not None:
        cfg.event_margin_r = max(0, int(round(cfg.event_margin_r * ratio_x)))

    if cfg.event_margin_v is not None:
        cfg.event_margin_v = max(0, int(round(cfg.event_margin_v * ratio_y)))
    # ratio field keeps as-is (relative)
    # cfg.event_margin_v_ratio unchanged
    cfg.play_res_x = int(new_res_x)
    cfg.play_res_y = int(new_res_y)

    # ✅ 每行字数按宽度缩放
    cfg.max_line_char_zh = max(8, int(round(cfg.max_line_char_zh * ratio_x)))
    cfg.max_line_char_en = max(16, int(round(cfg.max_line_char_en * ratio_x)))

    if scale_fonts:
        cfg.zh_style.fontsize = max(1, int(round(cfg.zh_style.fontsize * ratio_y)))
        cfg.en_style.fontsize = max(1, int(round(cfg.en_style.fontsize * ratio_y)))
        cfg.zh_style.outline = max(0, int(round(cfg.zh_style.outline * ratio_y)))
        cfg.en_style.outline = max(0, int(round(cfg.en_style.outline * ratio_y)))
        cfg.zh_style.shadow = max(0, int(round(cfg.zh_style.shadow * ratio_y)))
        cfg.en_style.shadow = max(0, int(round(cfg.en_style.shadow * ratio_y)))

        # ✅ L/R 按宽度缩放，V 按高度缩放
        cfg.zh_style.margin_l = max(0, int(round(cfg.zh_style.margin_l * ratio_x)))
        cfg.zh_style.margin_r = max(0, int(round(cfg.zh_style.margin_r * ratio_x)))
        cfg.zh_style.margin_v = max(0, int(round(cfg.zh_style.margin_v * ratio_y)))

        cfg.en_style.margin_l = max(0, int(round(cfg.en_style.margin_l * ratio_x)))
        cfg.en_style.margin_r = max(0, int(round(cfg.en_style.margin_r * ratio_x)))
        cfg.en_style.margin_v = max(0, int(round(cfg.en_style.margin_v * ratio_y)))

    return cfg

def generate_ass(
    segments: List[Dict],
    ass_path: str,
    *,
    cfg: AssConfig,
    speed_up: float = 1.0,
) -> None:
    """根据 segments 生成 ASS。"""
    if cfg.bilingual:
        if cfg.split_for_zh:
            segments = split_text_by_punctuation(segments)
    else:
        segments = split_text_by_punctuation(segments)

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {cfg.play_res_x}\n"
        f"PlayResY: {cfg.play_res_y}\n"
        f"WrapStyle: {cfg.wrap_style}\n"
        f"ScaledBorderAndShadow: {'yes' if cfg.scaled_border_and_shadow else 'no'}\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"{cfg.zh_style.to_ass_line()}\n"
        f"{cfg.en_style.to_ass_line()}\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header)
        # event-level margins (0 means "use Style margins")
        ev_ml = int(cfg.event_margin_l) if cfg.event_margin_l is not None else 0
        ev_mr = int(cfg.event_margin_r) if cfg.event_margin_r is not None else 0
        if cfg.event_margin_v is not None:
            ev_mv = int(cfg.event_margin_v)
        elif cfg.event_margin_v_ratio is not None:
            ev_mv = int(round(cfg.play_res_y * float(cfg.event_margin_v_ratio)))
        else:
            ev_mv = 0
        for item in segments:
            start_sec = float(item.get("start", 0.0)) / float(speed_up)
            end_sec = float(item.get("end", 0.0)) / float(speed_up)

            start_ts = format_timestamp_ass(start_sec)
            end_ts = format_timestamp_ass(end_sec)

            en = esc_ass_text((item.get("text", "") or "").strip())
            zh = esc_ass_text((item.get("translation", "") or "").strip())

            if cfg.language_mode == "both":
                if not cfg.bilingual:
                    zh_wrapped = wrap_zh_ass(zh, cfg.max_line_char_zh)
                    text_out = f"{{\\r{cfg.zh_style.name}}}{zh_wrapped}"
                    base_style = cfg.zh_style.name
                else:
                    zh_wrapped = wrap_zh_ass(zh, cfg.max_line_char_zh) if zh else ""
                    en_wrapped = wrap_en_ass(en, cfg.max_line_char_en) if en else ""

                    if zh_wrapped and en_wrapped:
                        if cfg.bilingual_order == "ZH_ABOVE_EN":
                            text_out = (
                                f"{{\\r{cfg.zh_style.name}}}{zh_wrapped}"
                                r"\N"
                                f"{{\\r{cfg.en_style.name}}}{en_wrapped}"
                            )
                        else:
                            text_out = (
                                f"{{\\r{cfg.en_style.name}}}{en_wrapped}"
                                r"\N"
                                f"{{\\r{cfg.zh_style.name}}}{zh_wrapped}"
                            )
                        base_style = cfg.zh_style.name
                    elif zh_wrapped:
                        text_out = f"{{\\r{cfg.zh_style.name}}}{zh_wrapped}"
                        base_style = cfg.zh_style.name
                    else:
                        text_out = f"{{\\r{cfg.en_style.name}}}{en_wrapped}"
                        base_style = cfg.en_style.name

            elif cfg.language_mode == "zh_only":
                # Only output Chinese subtitles
                zh_wrapped = wrap_zh_ass(zh, cfg.max_line_char_zh) if zh else ""
                text_out = f"{{\\r{cfg.zh_style.name}}}{zh_wrapped}"
                base_style = cfg.zh_style.name

            elif cfg.language_mode == "en_only":
                # Only output English subtitles
                en_wrapped = wrap_en_ass(en, cfg.max_line_char_en) if en else ""
                text_out = f"{{\\r{cfg.en_style.name}}}{en_wrapped}"
                base_style = cfg.en_style.name

            f.write(
                 f"Dialogue: 0,{start_ts},{end_ts},{base_style},,"
                f"{ev_ml},{ev_mr},{ev_mv},,"
                f"{text_out}\n" )

# -----------------------------
# ffmpeg helpers
# -----------------------------
def which_binary(path: str) -> Optional[str]:
    try:
        p = Path(path)
        if p.is_file():
            return str(p)
    except Exception:
        pass
    return None


def resolve_ffmpeg_bins(ffmpeg_bin: Optional[str] = None, ffprobe_bin: Optional[str] = None) -> tuple[str, str]:
    ffmpeg = which_binary(ffmpeg_bin) if ffmpeg_bin else None
    ffprobe = which_binary(ffprobe_bin) if ffprobe_bin else None
    return (ffmpeg or "ffmpeg", ffprobe or "ffprobe")


def run_cmd(cmd: List[str]) -> int:
    logger.info("Running: " + " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        logger.warning(f"Command failed ({p.returncode}). stderr:\n{(p.stderr or '')[:2000]}")
    return p.returncode


def ffprobe_has_stream(ffprobe_bin: str, media_path: str, stream_selector: str) -> bool:
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", stream_selector,
        "-show_entries", "stream=index",
        "-of", "json",
        media_path
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return False
    try:
        info = json.loads(p.stdout or "{}")
        return bool(info.get("streams"))
    except Exception:
        return False


def ffprobe_has_video(ffprobe_bin: str, video_path: str) -> bool:
    return ffprobe_has_stream(ffprobe_bin, video_path, "v:0")


def ffprobe_has_audio(ffprobe_bin: str, video_path: str) -> bool:
    return ffprobe_has_stream(ffprobe_bin, video_path, "a:0")

def get_video_resolution(ffprobe_bin: str, video_path: str) -> tuple[int, int]:
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return (1920, 1080)

    try:
        info = json.loads(result.stdout or "{}")
        stream = (info.get("streams") or [{}])[0]
        w = int(stream.get("width") or 1920)
        h = int(stream.get("height") or 1080)
        return (max(1, w), max(1, h))
    except Exception:
        return (1920, 1080)
def get_aspect_ratio(ffprobe_bin: str, video_path: str) -> float:
    w, h = get_video_resolution(ffprobe_bin, video_path)
    return float(w) / max(1.0, float(h))


def convert_resolution(aspect_ratio: float, resolution: str = "1080p") -> tuple[int, int]:
    base = int(resolution[:-1])  # 1080p -> 1080
    if aspect_ratio < 1:
        width = base
        height = int(width / aspect_ratio)
    else:
        height = base
        width = int(height * aspect_ratio)

    width -= width % 2
    height -= height % 2
    return width, height


def escape_filter_filename(path: str) -> str:
    """
    ffmpeg filtergraph 中 subtitles=filename=... 的转义：
      - 用 /
      - 转义 ':' 和 "'"（Windows 盘符、路径等）
    """
    s = str(path).replace("\\", "/")
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    return s


def build_atempo_filter(speed: float) -> str:
    """atempo 仅支持 0.5~2.0，超过则串联多个 atempo"""
    speed = float(speed)
    if speed <= 0:
        raise ValueError("speed_up must be > 0")

    filters: List[str] = []
    remain = speed
    while remain > 2.0:
        filters.append("atempo=2.0")
        remain /= 2.0
    while remain < 0.5:
        filters.append("atempo=0.5")
        remain /= 0.5
    filters.append(f"atempo={remain:.6f}".rstrip("0").rstrip("."))
    return ",".join(filters)


def build_filter_complex(
    *,
    ass_path: Optional[str],
    speed_up: float,
    subtitles: bool,
    audio_in_label: Optional[str],  # None => no audio chain
    video_in_label: str = "0:v",
) -> str:
    """统一组装 filter_complex：视频 setpts + 可选字幕；音频可选 atempo"""
    parts: List[str] = []
    video_speed = f"setpts=PTS/{float(speed_up)}"

    if subtitles and ass_path:
        sub = f"subtitles=filename='{ass_path}':charenc=UTF-8"
        parts.append(f"[{video_in_label}]{video_speed},{sub}[v]")
    else:
        parts.append(f"[{video_in_label}]{video_speed}[v]")

    if audio_in_label:
        audio_speed = build_atempo_filter(speed_up)
        parts.append(f"[{audio_in_label}]{audio_speed}[a]")

    return ";".join(parts)


def find_download_video(folder_path: Path, ffprobe_bin: str) -> Optional[Path]:
    """在目录中查找 download.* 的视频文件（mp4/mkv/webm...），优先 mp4。"""
    candidates: List[Path] = []
    for p in folder_path.glob("download.*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
            continue
        candidates.append(p)

    if not candidates:
        return None

    priority = {".mp4": 0, ".mkv": 1, ".webm": 2, ".mov": 3, ".m4v": 4, ".avi": 5}
    candidates.sort(key=lambda x: priority.get(x.suffix.lower(), 999))

    for p in candidates:
        if ffprobe_has_video(ffprobe_bin, str(p)):
            return p
    return None


# -----------------------------
# Main pipeline
# -----------------------------
@dataclass
class VideoSynthesisConfig:
    ffmpeg_bin: str = "/usr/bin/ffmpeg"
    ffprobe_bin: str = "/usr/bin/ffprobe"

    subtitles: bool = True
    speed_up: float = 1.0
    fps: int = 30
    resolution: str = "1080p"

    audio_mode: AudioMode = "combined"
    ass_resolution_mode: Literal["input", "output"] = "input"
    # ✅ 样式模板（会在每个视频按输出分辨率缩放）
    ass_template: Optional[AssConfig] = None
    ass_template_scale_fonts: bool = True


def synthesize_video(folder: str, cfg: VideoSynthesisConfig) -> None:
    """在 folder 里合成 video.mp4 + subtitles.ass。"""
    folder_path = Path(folder)

    output_video = folder_path / "video.mp4"
    if output_video.exists():
        logger.info(f"Video already synthesized in {folder}")
        return

    translation_path = folder_path / "translation.json"
    if not translation_path.exists():
        logger.warning(f"Missing translation.json in {folder}, skip.")
        return

    input_video = find_download_video(folder_path, cfg.ffprobe_bin)
    if input_video is None or not input_video.exists():
        logger.warning(f"Missing download.* video (mp4/mkv/webm/...) in {folder}, skip.")
        return

    input_audio = folder_path / "audio_combined.wav"
    if cfg.audio_mode == "combined" and not input_audio.exists():
        logger.warning(f"audio_mode=combined but missing audio_combined.wav in {folder}, skip.")
        return

    with open(translation_path, "r", encoding="utf-8") as f:
        segments = json.load(f)

    # output resolution + ASS PlayRes
    # output resolution
    aspect_ratio = get_aspect_ratio(cfg.ffprobe_bin, str(input_video))
    width, height = convert_resolution(aspect_ratio, cfg.resolution)
    out_resolution = f"{width}x{height}"

    # ✅ 原视频分辨率
    in_w, in_h = get_video_resolution(cfg.ffprobe_bin, str(input_video))

    # ✅ ASS 用哪个分辨率作为“字号/换行”的基准
    if cfg.ass_resolution_mode == "input":
        ass_w, ass_h = in_w, in_h
    else:
        ass_w, ass_h = width, height

    # ASS config
    if cfg.ass_template is None:
        ass_cfg = AssConfig.preset_for_resolution(
            play_res_x=ass_w,
            play_res_y=ass_h,
            bilingual=True,
            bilingual_order="ZH_ABOVE_EN",
            font_zh="Noto Sans CJK SC",
            font_en="Noto Sans CJK SC",
            zh_color="#FFFFFF",
            en_color="#FFFFFF",
            outline_color="#000000",
            back_alpha=100,
            outline_enabled=True,
            use_box=False,
        )
    else:
        ass_cfg = scale_ass_config(cfg.ass_template, ass_w, ass_h, scale_fonts=cfg.ass_template_scale_fonts)
    # generate subtitles.ass
    ass_path = folder_path / "subtitles.ass"
    generate_ass(segments, str(ass_path), cfg=ass_cfg, speed_up=cfg.speed_up)

    ass_for_ffmpeg = escape_filter_filename(str(ass_path))

    # Assemble ffmpeg command
    ffmpeg_cmd: List[str] = [cfg.ffmpeg_bin, "-i", str(input_video)]

    video_has_audio = ffprobe_has_audio(cfg.ffprobe_bin, str(input_video))
    audio_in_label: Optional[str] = None
    maps: List[str] = []

    if cfg.audio_mode == "combined":
        ffmpeg_cmd += ["-i", str(input_audio)]
        audio_in_label = "1:a"
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        # audio_mode == original
        if video_has_audio:
            audio_in_label = "0:a"
            maps = ["-map", "[v]", "-map", "[a]"]
        else:
            logger.warning(f"audio_mode=original but video has no audio stream: {input_video}")
            audio_in_label = None
            maps = ["-map", "[v]", "-an"]

    filter_complex = build_filter_complex(
        ass_path=ass_for_ffmpeg if cfg.subtitles else None,
        speed_up=cfg.speed_up,
        subtitles=cfg.subtitles,
        audio_in_label=audio_in_label,
        video_in_label="0:v",
    )

    ffmpeg_cmd += [
        "-filter_complex", filter_complex,
        *maps,
        "-r", str(cfg.fps),
        "-s", out_resolution,
        "-c:v", "libx264",
    ]
    if audio_in_label:
        ffmpeg_cmd += ["-c:a", "aac"]

    ffmpeg_cmd += [str(output_video), "-y"]

    run_cmd(ffmpeg_cmd)
    time.sleep(0.2)


def synthesize_all_video_under_folder(folder: str, cfg: VideoSynthesisConfig) -> str:
    """遍历 folder 下所有子目录：有 download.* 且无 video.mp4 的目录会被处理。"""
    folder_path = Path(folder)

    for root, _, _ in os.walk(folder_path):
        root_path = Path(root)
        input_video = find_download_video(root_path, cfg.ffprobe_bin)
        output_video = root_path / "video.mp4"

        if input_video is not None and not output_video.exists():
            synthesize_video(str(root_path), cfg)

    return f"Synthesized all videos under {folder}"


# -----------------------------
# Example usage (你只需要改“模板样式”这一段)
# -----------------------------
def main(folder, is_short=False, zh_olny=False):
    # 如果 /usr/bin/ffmpeg 不存在，会自动退回到 PATH 里的 ffmpeg/ffprobe
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg_bins("/usr/bin/ffmpeg", "/usr/bin/ffprobe")

    # folder = r"youdub/videos_bestf111/Productive Inside/20250308 Train Your Brain for MAXIMUM DISCIPLINE with The Lotus Method"

    # ✅ 这里是“显眼参数区”：
    ass_template = AssConfig.preset_for_resolution(
        # play_res_x=1920,
        # play_res_y=1080,
        bilingual=True,
        bilingual_order="ZH_ABOVE_EN",  # ✅ 中英上下关系：EN_ABOVE_ZH / ZH_ABOVE_EN

        # ✅ 字体
        font_zh="Noto Sans CJK SC",
        font_en="Noto Sans CJK SC",

        # ✅ 文字颜色
        en_color="#FFFFFF",
        zh_color="#FFFF00",

        # ✅ 描边（边框）
        outline_enabled=True,
        outline_px=4,
        outline_color="#000000",

        # ✅ 背景框（可选）
        use_box=False,      # True => BorderStyle=3
        back_alpha=120,     # 背景透明度（0不透明 -> 255全透明）
    )
    # 你也可以更细粒度地直接改 style 字段：
    ass_template.zh_style.fontsize = 70
    ass_template.en_style.fontsize = 42
    # ass_template.zh_style.outline = 0  # 关闭描边
    # ass_template.zh_style.border_style = 3  # 强制背景框
    # ass_template.zh_style.back_colour = ass_color_from_hex("#000000", alpha=160)


    if is_short:
        ass_template.language_mode = "zh_only"    # 只显示中文
        ass_template.zh_style.fontsize = 50
        ass_template.event_margin_v_ratio = 0.15  # 距离底部=PlayResY的8%（Alignment=2 时，数值越大越靠上）

    if zh_olny:
        ass_template.language_mode = "zh_only"    # 只显示中文



    cfg = VideoSynthesisConfig(
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        subtitles=True,
        speed_up=1.0,
        fps=30,
        resolution="1080p",
        audio_mode="original",    #
        ass_template=ass_template,              # ✅ 把模板传进去
        ass_template_scale_fonts=True,          # ✅ 按输出分辨率自动缩放字体/描边/margin
    )

    synthesize_all_video_under_folder(folder, cfg)


if __name__ == "__main__":
    main()
