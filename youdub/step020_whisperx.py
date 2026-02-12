# -*- coding: utf-8 -*-
import json
import time
import librosa
import numpy as np
import whisperx
import os
import re
import math
import inspect
from collections import Counter
from loguru import logger
from dotenv import load_dotenv
import torch
import torch.serialization

# ===============================
# ✅ 新增：MLM (transformers) 用于无监督断点评分
# ===============================
try:
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    _TRANSFORMERS_OK = True
except Exception as e:
    _TRANSFORMERS_OK = False
    AutoTokenizer = None
    AutoModelForMaskedLM = None
    logger.warning(f"transformers not available. MLM chunking disabled. err={e}")


# --- 强力修复补丁开始 ---
try:
    from omegaconf.listconfig import ListConfig
    from omegaconf.dictconfig import DictConfig
    from omegaconf.base import ContainerMetadata, Node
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

load_dotenv()
from .utils import save_wav

whisper_model = None
diarize_model = None
align_model = None
language_code = None
align_metadata = None

# ✅ Cadence & SaT
cadence_model = None
sat_model = None

# ✅ MLM scorer
mlm_scorer = None

os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['https_proxy'] = 'http://127.0.0.1:7890'
os.environ['PYTHONWARNINGS'] = 'ignore'


# ===============================
# ✅ 基础工具
# ===============================

ENDING_PUNCTS = set(list('!"\')].:;?}~'))
BREAK_PUNCTS = set([",", ";", ":", "—", "–", "-", "…"])
SENTENCE_END_RE = re.compile(r'[.!?]["\')\]]?$')


def _safe_time(val, fallback):
    return fallback if val is None else float(val)

def _majority_speaker(words, default="SPEAKER_00"):
    speakers = [w.get("speaker") for w in words if w.get("speaker")]
    if not speakers:
        return default
    return Counter(speakers).most_common(1)[0][0]

def _join_words(words):
    toks = [w.get("word", "") for w in words if w.get("word")]
    if not toks:
        return ""
    has_leading_spaces = any(t.startswith(" ") for t in toks[1:])
    if has_leading_spaces:
        text = "".join(toks)
    else:
        text = ""
        for tok in toks:
            t = tok.strip()
            if not t:
                continue
            if not text:
                text = t
                continue
            # 标点不加空格
            if re.match(r"^[.,!?;:%)\]}\"]$", t):
                text += t
                continue
            # 缩写合并
            if t in ["'s", "n't", "'re", "'ve", "'ll", "'d", "’s", "’t", "’re", "’ve", "’ll", "’d"]:
                text += t
                continue
            text += " " + t
    text = re.sub(r"\s+", " ", text).strip()
    return text

def flatten_aligned_words(aligned_segments):
    words_all = []
    for seg in aligned_segments or []:
        seg_start = float(seg.get("start", 0.0) or 0.0)
        seg_end = float(seg.get("end", seg_start) or seg_start)
        for w in (seg.get("words") or []):
            ww = dict(w)
            ww["start"] = _safe_time(ww.get("start"), seg_start)
            ww["end"] = _safe_time(ww.get("end"), seg_end)
            if ww["end"] < ww["start"]:
                ww["end"] = ww["start"]
            if "speaker" not in ww or ww["speaker"] is None:
                if seg.get("speaker") is not None:
                    ww["speaker"] = seg.get("speaker")
            words_all.append(ww)
    return words_all


# ===============================
# ✅ Cadence → SaT 映射工具（保持）
# ===============================

_PUNCT_ONLY_RE = re.compile(r"^[^\w\s]+$", re.UNICODE)

def _is_punct_only(tok: str) -> bool:
    if tok is None:
        return False
    t = tok.strip()
    return bool(t) and bool(_PUNCT_ONLY_RE.match(t))

def _clean_word_for_cadence_input(tok: str) -> str:
    if tok is None:
        return ""
    t = tok.strip()
    t = t.strip(" \t\r\n\"“”'‘’()[]{}<>")
    t = re.sub(r"^[\.,!?;:]+", "", t)
    t = re.sub(r"[\.,!?;:]+$", "", t)
    return t.strip()

def tokenize_and_attach_punct(sentence_text: str):
    raw = (sentence_text or "").strip()
    if not raw:
        return []
    parts = raw.split()
    out = []
    prefix = ""
    for p in parts:
        if not p:
            continue
        if _is_punct_only(p):
            if out:
                out[-1] = out[-1] + p
            else:
                prefix += p
            continue
        if prefix:
            p = prefix + p
            prefix = ""
        out.append(p)
    if prefix and out:
        out[-1] = out[-1] + prefix
    return out

def build_sentence_segments_cadence_sat(aligned_segments, lang_hint="en"):
    global cadence_model, sat_model
    words_all = flatten_aligned_words(aligned_segments)
    if not words_all:
        return []

    input_tokens = [_clean_word_for_cadence_input(w.get("word", "")) for w in words_all]
    for i, t in enumerate(input_tokens):
        if not t:
            input_tokens[i] = (words_all[i].get("word", "") or "").strip()
    input_text = " ".join(input_tokens).strip()

    punct_text = input_text
    if cadence_model is not None:
        try:
            punct_text = cadence_model.punctuate([input_text], batch_size=1)[0]
        except Exception as e:
            logger.warning(f"[Cadence] punctuate failed, fallback. err={e}")
            punct_text = input_text

    sent_texts = [punct_text]
    if sat_model is not None:
        try:
            res = sat_model.split(punct_text)
            if isinstance(res, (list, tuple)):
                sent_texts = [s for s in res if (s or "").strip()]
            else:
                sent_texts = [s for s in list(res) if (s or "").strip()]
        except Exception as e:
            logger.warning(f"[SaT] split failed, fallback to single sentence. err={e}")
            sent_texts = [punct_text]

    sent_tokens_list = [tokenize_and_attach_punct(s) for s in sent_texts]
    counts = [len(toks) for toks in sent_tokens_list]
    total = sum(counts)
    target = len(words_all)

    if total <= 0:
        sent_tokens_list = [input_tokens]
        counts = [len(input_tokens)]
        total = counts[0]

    if total < target:
        counts[-1] += (target - total)
        total = target

    if total > target:
        excess = total - target
        for i in range(len(counts) - 1, -1, -1):
            if excess <= 0:
                break
            reducible = max(0, counts[i] - 1)
            d = min(reducible, excess)
            counts[i] -= d
            excess -= d
        if excess > 0:
            counts = [target]
            sent_tokens_list = [input_tokens]

    sentence_segments = []
    wi = 0
    for si, c in enumerate(counts):
        if c <= 0:
            continue
        span = words_all[wi: wi + c]
        if not span:
            continue

        toks = sent_tokens_list[si] if si < len(sent_tokens_list) else []
        if len(toks) > c:
            extra = toks[c:]
            toks = toks[:c]
            if toks:
                toks[-1] = toks[-1] + " " + " ".join(extra)

        aligned_words = []
        for j, w in enumerate(span):
            ww = dict(w)
            if j < len(toks) and toks[j]:
                ww["word"] = toks[j]
            else:
                ww["word"] = (w.get("word", "") or "").strip()
            aligned_words.append(ww)

        seg_start = float(aligned_words[0]["start"])
        seg_end = float(aligned_words[-1]["end"])
        seg_text = _join_words(aligned_words)
        seg_speaker = _majority_speaker(aligned_words, default="SPEAKER_00")

        sentence_segments.append({
            "start": seg_start,
            "end": seg_end,
            "text": seg_text,
            "words": aligned_words,
            "speaker": seg_speaker,
        })
        wi += c

    if wi < len(words_all):
        span = words_all[wi:]
        aligned_words = []
        for w in span:
            ww = dict(w)
            ww["word"] = (w.get("word", "") or "").strip()
            aligned_words.append(ww)
        sentence_segments.append({
            "start": float(aligned_words[0]["start"]),
            "end": float(aligned_words[-1]["end"]),
            "text": _join_words(aligned_words),
            "words": aligned_words,
            "speaker": _majority_speaker(aligned_words, default="SPEAKER_00"),
        })

    return sentence_segments


# ===============================
# ✅ Route A：MLM 无监督断点评分器
# ===============================

def _logsumexp(vals):
    if not vals:
        return -1e9
    m = max(vals)
    if m < -1e8:
        return m
    s = sum(math.exp(v - m) for v in vals)
    return m + math.log(s)

class MLMBreakScorer:
    """
    用 Masked LM 评估：在某个词后面“像不像应该出现标点/断点”
    做法：构造 `... left<mask> right ...`，取 mask 位置对 {.,?!,;:} 的 logprob 之 logsumexp
    """
    def __init__(self,
                 model_name="roberta-base",
                 device="cpu",
                 max_length=128,
                 left_window=18,
                 right_window=18,
                 batch_size=16):
        if not _TRANSFORMERS_OK:
            raise RuntimeError("transformers not installed")

        self.device = device
        self.max_length = max_length
        self.left_window = left_window
        self.right_window = right_window
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.model.eval()
        self.model.to(device)

        # punctuation candidates
        cand = [".", ",", "?", "!", ";", ":"]
        ids = []
        for t in cand:
            tid = self.tokenizer.convert_tokens_to_ids(t)
            if tid is None:
                continue
            if isinstance(tid, int) and tid != self.tokenizer.unk_token_id:
                ids.append(tid)
        self.punct_token_ids = list(set(ids))

        if not self.punct_token_ids:
            logger.warning("No punctuation token ids found in tokenizer vocab; scorer will be weak.")

        self.mask_token = self.tokenizer.mask_token
        self.mask_id = self.tokenizer.mask_token_id

    @staticmethod
    def _strip_token(tok: str) -> str:
        return (tok or "").strip()

    def score_breaks(self, tokens):
        """
        tokens: list[str] words of a sentence (already contains punctuation injected by Cadence)
        returns: scores list length (n-1), higher => more natural to break after i
        """
        n = len(tokens)
        if n <= 1:
            return []

        # 如果当前位置已经有强标点，就直接给高分，避免 MLM 误判
        def strong_punct(tok: str) -> float:
            t = (tok or "").strip()
            if re.search(r'[.!?]["\')\]]?$', t):
                return 8.0
            if re.search(r'[,;:…—–-]$', t):
                return 5.0
            return 0.0

        scores = [0.0] * (n - 1)

        texts = []
        idx_map = []  # batch item -> boundary i
        for i in range(n - 1):
            sp = strong_punct(tokens[i])
            if sp > 0:
                scores[i] = sp
                continue

            l0 = max(0, i - self.left_window + 1)
            r1 = min(n, i + 1 + self.right_window)

            left = " ".join(self._strip_token(t) for t in tokens[l0:i + 1]).strip()
            right = " ".join(self._strip_token(t) for t in tokens[i + 1:r1]).strip()

            if not left or not right:
                # 句首/句尾附近不靠 MLM
                scores[i] = 0.0
                continue

            # ✅ 关键：mask 紧贴 left，避免出现 "word , next" 这种空格逗号
            masked = f"{left}{self.mask_token} {right}"
            texts.append(masked)
            idx_map.append(i)

        if not texts:
            return scores

        with torch.no_grad():
            for b0 in range(0, len(texts), self.batch_size):
                batch_texts = texts[b0:b0 + self.batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc)
                logits = out.logits  # (B, L, V)

                input_ids = enc["input_ids"]
                # 找 mask index（每条一处）
                for bi in range(input_ids.size(0)):
                    pos = (input_ids[bi] == self.mask_id).nonzero(as_tuple=False)
                    if pos.numel() == 0:
                        i = idx_map[b0 + bi]
                        scores[i] = -5.0
                        continue
                    mi = int(pos[0].item())

                    logp = torch.log_softmax(logits[bi, mi], dim=-1)
                    vals = []
                    for tid in self.punct_token_ids:
                        vals.append(float(logp[tid].item()))
                    i = idx_map[b0 + bi]
                    scores[i] = _logsumexp(vals)

        # 归一化：让分数更可控（可选）
        # 典型 logsumexp 在 [-20, -2] 区间，我们做个线性拉伸到更直观范围
        for i in range(len(scores)):
            # strong_punct 已经是正数了，不动
            if scores[i] >= 3.0:
                continue
            # 将负值映射到大致 [0, 4]
            scores[i] = max(0.0, min(4.0, (scores[i] + 12.0) / 3.0))

        return scores


def load_mlm_scorer(model_name="roberta-base", device="cpu"):
    """
    质量优先默认用 CPU（避免跟 whisper 占同一块 GPU 显存导致 OOM）
    """
    global mlm_scorer
    if mlm_scorer is not None:
        return
    if not _TRANSFORMERS_OK:
        logger.warning("transformers missing, mlm chunking disabled.")
        mlm_scorer = None
        return
    logger.info(f"Loading MLM break scorer: {model_name} on {device}")
    t0 = time.time()
    mlm_scorer = MLMBreakScorer(model_name=model_name, device=device)
    logger.info(f"Loaded MLM scorer in {time.time() - t0:.2f}s")
import re

_NUM_RE = re.compile(r"^\d+([.,]\d+)?$", re.I)
_AMPM_RE = re.compile(r"^(a\.?m\.?|p\.?m\.?)$", re.I)

# 可选：常见单位（不是 bigram 维护，属于“类型规则”）
_UNIT_RE = re.compile(
    r"^(%|percent|°c|°f|kg|g|mg|lb|lbs|km|m|cm|mm|mi|mph|kph|bpm|hz|khz|mhz|gb|mb|kb)$",
    re.I
)

def _strip_edge_punct(s: str) -> str:
    if s is None:
        return ""
    t = s.strip().replace("’", "'")
    # 去掉两端引号括号
    t = t.strip(" \t\r\n\"“”'‘’()[]{}<>")
    # 去掉两端标点（保留内部，比如 a.m）
    t = re.sub(r"^[\.,!?;:]+", "", t)
    t = re.sub(r"[\.,!?;:]+$", "", t)
    return t.strip()

def _should_merge_atomic(a_word: str, b_word: str) -> bool:
    a = _strip_edge_punct(a_word)
    b = _strip_edge_punct(b_word)

    # 规则1：数字 + am/pm/a.m/p.m 绝对不可拆
    if _NUM_RE.match(a) and _AMPM_RE.match(b):
        return True

    # 规则2（可选但非常有用）：数字 + 单位（10 % / 37 °C / 5 km）
    if _NUM_RE.match(a) and _UNIT_RE.match(b):
        return True

    return False

def merge_atomic_words(words):
    """
    把不可拆的 token 对合并成一个“原子词”，从根上禁止 DP 在中间断开。
    输入/输出都是 whisperx 的 word dict list。
    """
    if not words:
        return words

    merged = []
    i = 0
    while i < len(words):
        w = dict(words[i])
        if i < len(words) - 1 and _should_merge_atomic(w.get("word", ""), words[i + 1].get("word", "")):
            w2 = dict(words[i + 1])

            # 合并文本：中间保证一个空格
            w_text = (w.get("word", "") or "").strip()
            w2_text = (w2.get("word", "") or "").strip()
            new_text = (w_text + " " + w2_text).strip()

            # 合并时间戳：start 用第一个，end 用第二个
            new_start = w.get("start")
            new_end = w2.get("end")

            # speaker：两者多数（或优先第一个）
            spk = w.get("speaker") or w2.get("speaker") or "SPEAKER_00"
            spk = Counter([x for x in [w.get("speaker"), w2.get("speaker")] if x]).most_common(1)[0][0] if \
                any([w.get("speaker"), w2.get("speaker")]) else spk

            w = {
                **w,
                "word": new_text,
                "start": new_start,
                "end": new_end,
                "speaker": spk,
                # 可选：保留原词，方便 debug
                # "atomic_parts": [w_text, w2_text]
            }
            merged.append(w)
            i += 2
        else:
            merged.append(w)
            i += 1

    return merged


# ===============================
# ✅ Route A：约束 DP 解码的 chunk 切分（替换你的旧函数）
# ===============================

def split_sentence_into_caption_chunks(sentence_seg,
                                      max_chars=42,
                                      max_duration=5.0,
                                      min_duration=0.5,
                                      soft_overflow_chars=10,
                                      soft_overflow_duration=1.0):
    """
    Route A：
    - 先用 MLM 给每个词后断点打分（越大越自然）
    - 再用 DP 在字符/时长约束下选“全局最优”的断点集合
    """
    words = merge_atomic_words(sentence_seg.get("words") or [])

    if not words:
        return [{
            "start": float(sentence_seg["start"]),
            "end": float(sentence_seg["end"]),
            "text": (sentence_seg.get("text") or "").strip(),
            "speaker": sentence_seg.get("speaker", "SPEAKER_00"),
        }]

    sent_start = float(sentence_seg["start"])
    sent_end = float(sentence_seg["end"])
    sentence_speaker = sentence_seg.get("speaker", "SPEAKER_00")

    tokens = [(w.get("word") or "").strip() for w in words]

    # pause bonus（来自时间戳）
    def pause_bonus(i: int) -> float:
        if i < 0 or i >= len(words) - 1:
            return 0.0
        e = words[i].get("end")
        s = words[i + 1].get("start")
        if e is None or s is None:
            return 0.0
        gap = float(s) - float(e)
        if gap >= 0.45:
            return 3.5
        if gap >= 0.30:
            return 2.6
        if gap >= 0.20:
            return 1.8
        if gap >= 0.12:
            return 1.0
        return 0.0

    # 如果没加载 MLM，就退化为 pause+标点（仍能跑）
    if mlm_scorer is not None:
        mlm_scores = mlm_scorer.score_breaks(tokens)
    else:
        mlm_scores = [0.0] * (len(tokens) - 1)

    # 合成断点评分：MLM 为主，pause 为辅
    # 你可以调权重：想更“按停顿切”就加大 pause
    break_scores = []
    for i in range(len(tokens) - 1):
        s = 1.4 * mlm_scores[i] + 0.8 * pause_bonus(i)
        break_scores.append(s)

    # ---- DP ----
    n = len(words)
    INF = 1e18
    dp = [INF] * (n + 1)
    nxt = [-1] * (n + 1)
    dp[n] = 0.0

    target_chars = max(16, int(max_chars * 0.86))
    target_dur = max(1.2, float(max_duration) * 0.78)

    def chunk_time(i, j_inclusive):
        w0 = words[i]
        w1 = words[j_inclusive]
        st = _safe_time(w0.get("start"), sent_start)
        ed = _safe_time(w1.get("end"), sent_end)
        if ed < st:
            ed = st
        return st, ed, ed - st

    def chunk_text(i, j_inclusive):
        return _join_words(words[i:j_inclusive + 1])

    def chunk_len(i, j_inclusive):
        return len(chunk_text(i, j_inclusive))

    for i in range(n - 1, -1, -1):
        # 最多向后看 80 个词，避免 DP 爆炸
        for j in range(i, min(n, i + 80)):
            st, ed, dur = chunk_time(i, j)
            if dur <= 0:
                continue
            txt = chunk_text(i, j)
            chars = len(txt)

            # 硬约束（允许小幅 overflow）
            if chars > max_chars + soft_overflow_chars:
                break
            if dur > max_duration + soft_overflow_duration:
                break

            # 最短显示时长
            if dur < min_duration and j < n - 1:
                continue

            # shape cost：别老贴着 max（那会很“尺子切割”）
            len_cost = ((chars - target_chars) / max(1.0, target_chars)) ** 2
            dur_cost = ((dur - target_dur) / max(1.0, target_dur)) ** 2

            # boundary bonus：如果不是最后一块，越“自然”越应该切
            boundary = 0.0
            if j < n - 1:
                boundary = break_scores[j]  # 在 j 和 j+1 之间切
            # cut cost：分数越大，代价越小（鼓励切）
            cut_cost = -1.1 * boundary if j < n - 1 else 0.0

            # 如果超了 max_chars/max_duration，必须有足够的断点理由
            if (chars > max_chars or dur > max_duration) and j < n - 1:
                if boundary < 3.2:
                    continue

            total = 1.25 * len_cost + 1.05 * dur_cost + cut_cost + dp[j + 1]
            if total < dp[i]:
                dp[i] = total
                nxt[i] = j + 1

    # 兜底：DP 失败就整句一块
    if nxt[0] == -1:
        st = _safe_time(words[0].get("start"), sent_start)
        ed = _safe_time(words[-1].get("end"), sent_end)
        return [{
            "start": float(st),
            "end": float(ed),
            "text": _join_words(words),
            "speaker": _majority_speaker(words, default=sentence_speaker),
        }]

    # reconstruct
    chunks = []
    i = 0
    while i < n:
        j = nxt[i]
        if j == -1 or j <= i:
            j = min(n, i + 10)
        ws = words[i:j]
        text = _join_words(ws)
        st = _safe_time(ws[0].get("start"), sent_start)
        ed = _safe_time(ws[-1].get("end"), sent_end)
        spk = _majority_speaker(ws, default=sentence_speaker)
        chunks.append({
            "start": float(st),
            "end": float(ed),
            "text": text,
            "speaker": spk,
        })
        i = j

    # 尾块过短合并
    if len(chunks) >= 2:
        last = chunks[-1]
        prev = chunks[-2]
        if (last["end"] - last["start"]) < min_duration:
            prev["end"] = last["end"]
            prev["text"] = (prev["text"] + " " + last["text"]).strip()
            chunks.pop()

    return chunks


def build_caption_transcript(sentence_segments,
                             max_chars=42,
                             max_duration=5.0,
                             min_duration=1.0):
    caption = []
    for sid, sent in enumerate(sentence_segments):
        chunks = split_sentence_into_caption_chunks(
            sent,
            max_chars=max_chars,
            max_duration=max_duration,
            min_duration=min_duration
        )
        for cid, c in enumerate(chunks):
            c.update({
                "sentence_id": sid,
                "chunk_id": cid,
                "sentence_text": sent.get("text", "").strip(),
                "sentence_start": float(sent["start"]),
                "sentence_end": float(sent["end"]),
            })
            caption.append(c)
    return caption


# ===============================
# ✅ WhisperX 模型加载（保持）
# ===============================

def load_whisper_model(model_name: str = 'large-v3', download_root='models/ASR/whisper', device='auto'):
    if model_name == 'large':
        model_name = 'large-v3'
    global whisper_model
    if whisper_model is not None:
        return
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f'Loading WhisperX model: {model_name}')
    t_start = time.time()
    whisper_model = whisperx.load_model(model_name, download_root=download_root, device=device)
    logger.info(f'Loaded WhisperX model: {model_name} in {time.time() - t_start:.2f}s')

def load_align_model(language='en', device='auto'):
    global align_model, language_code, align_metadata
    if align_model is not None and language_code == language:
        return
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    language_code = language
    t_start = time.time()
    align_model, align_metadata = whisperx.load_align_model(language_code=language_code, device=device)
    logger.info(f'Loaded alignment model: {language_code} in {time.time() - t_start:.2f}s')

def load_diarize_model(device='auto'):
    global diarize_model
    if diarize_model is not None:
        return
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t_start = time.time()
    from whisperx.diarize import DiarizationPipeline
    diarize_model = DiarizationPipeline(use_auth_token=os.getenv('HF_TOKEN'), device=device)
    logger.info(f'Loaded diarization model in {time.time() - t_start:.2f}s')

def load_cadence_model(device='auto',
                       model_name="Cadence",
                       model_path=None,
                       max_length=300,
                       sliding_window=True,
                       verbose=False):
    global cadence_model
    if cadence_model is not None:
        return
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cpu_flag = (device == "cpu")

    d_type = "float32"
    if not cpu_flag:
        try:
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                d_type = "bfloat16"
            else:
                d_type = "float16"
        except Exception:
            d_type = "float16"

    PunctuationModel = None
    try:
        from cadence import PunctuationModel as _PM
        PunctuationModel = _PM
    except Exception:
        try:
            from Cadence import PunctuationModel as _PM
            PunctuationModel = _PM
        except Exception as e:
            logger.warning(f"Cadence not available (pip install cadence-punctuation). err={e}")
            cadence_model = None
            return

    logger.info(f'Loading Cadence punctuation model: {model_name} on {device}')
    t_start = time.time()
    try:
        cadence_model = PunctuationModel(
            model=model_name,
            model_path=model_path,
            cpu=cpu_flag,
            max_length=max_length,
            sliding_window=sliding_window,
            verbose=verbose,
            d_type=d_type
        )
    except TypeError:
        cadence_model = PunctuationModel(model_path or "")
    logger.info(f'Loaded Cadence model in {time.time() - t_start:.2f}s')

def load_sat_model(device='auto', model_name="sat-12l-sm"):
    global sat_model
    if sat_model is not None:
        return
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        from wtpsplit import SaT
    except Exception as e:
        logger.warning(f"wtpsplit not available (pip install wtpsplit). err={e}")
        sat_model = None
        return
    logger.info(f'Loading SaT model: {model_name} on {device}')
    t_start = time.time()
    sat_model = SaT(model_name)
    try:
        sat_model.to("cuda" if device == "cuda" else "cpu")
    except Exception:
        pass
    logger.info(f'Loaded SaT model in {time.time() - t_start:.2f}s')


# ===============================
# ✅ fallback：旧规则合并句子（只有在 Cadence/SaT 失败时才用）
# ===============================

def merge_aligned_segments_to_sentences(segments):
    merged = []
    buf = None
    for seg in segments:
        seg_text = (seg.get("text") or "").strip()
        seg_words = seg.get("words") or []
        if not seg_text and not seg_words:
            continue
        if buf is None:
            buf = {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": seg_text,
                "words": seg_words[:],
            }
            continue
        last_char = buf["text"][-1] if buf["text"] else ""
        buf_ends = (last_char in ENDING_PUNCTS) or bool(SENTENCE_END_RE.search(buf["text"]))
        if buf_ends:
            merged.append(buf)
            buf = {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": seg_text,
                "words": seg_words[:],
            }
        else:
            if buf["text"] and seg_text:
                buf["text"] += " " + seg_text
            elif seg_text:
                buf["text"] += seg_text
            buf["end"] = float(seg["end"])
            buf["words"].extend(seg_words)
    if buf is not None:
        merged.append(buf)
    for s in merged:
        s["speaker"] = _majority_speaker(s.get("words") or [], default="SPEAKER_00")
    return merged


# ===============================
# ✅ 关键：transcribe_audio（Cadence→SaT + RouteA Chunking）
# ===============================

def transcribe_audio(folder,
                     model_name: str = 'large',
                     download_root='models/ASR/whisper',
                     device='auto',
                     batch_size=32,
                     diarization=True,
                     min_speakers=None,
                     max_speakers=None,
                     max_chars=42,
                     max_duration=5.0,
                     min_duration=1.0,
                     # ✅ Cadence→SaT
                     use_cadence_sat=True,
                     cadence_model_name="Cadence",
                     cadence_model_path=None,
                     sat_model_name="sat-12l-sm",
                     # ✅ Route A：MLM scorer
                     use_mlm_chunking=True,
                     mlm_model_name="roberta-base",
                     mlm_device="cpu"):
    if os.path.exists(os.path.join(folder, 'transcript.json')):
        logger.info(f'Transcript already exists in {folder}')
        return True

    wav_path = os.path.join(folder, 'audio_vocals.wav')
    if not os.path.exists(wav_path):
        return False

    logger.info(f'Transcribing {wav_path}')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1) transcribe
    load_whisper_model(model_name, download_root, device)
    rec_result = whisper_model.transcribe(wav_path, batch_size=batch_size)

    lang = rec_result.get('language')
    if lang == 'nn' or not lang:
        logger.warning(f'No language detected in {wav_path}')
        return False

    # 2) align
    load_align_model(lang)
    aligned_result = whisperx.align(
        rec_result['segments'],
        align_model,
        align_metadata,
        wav_path,
        device,
        return_char_alignments=False
    )

    # 3) diarize
    if diarization:
        load_diarize_model(device)
        diarize_segments = diarize_model(wav_path, min_speakers=min_speakers, max_speakers=max_speakers)
        aligned_result = whisperx.assign_word_speakers(diarize_segments, aligned_result)

    aligned_segments = aligned_result.get("segments") or []
    if not aligned_segments:
        logger.warning(f"No aligned segments for {wav_path}")
        return False

    # 4) sentence segments: Cadence → SaT
    if use_cadence_sat:
        load_cadence_model(device="cpu" if device == "cuda" else device,
                           model_name=cadence_model_name,
                           model_path=cadence_model_path)
        load_sat_model(device=device, model_name=sat_model_name)
        sentence_segments = build_sentence_segments_cadence_sat(aligned_segments, lang_hint=lang)
        if not sentence_segments:
            logger.warning("Cadence→SaT produced empty sentences, fallback to old merge logic.")
            sentence_segments = merge_aligned_segments_to_sentences(aligned_segments)
    else:
        sentence_segments = merge_aligned_segments_to_sentences(aligned_segments)

    # 5) Route A：load MLM scorer（只加载一次）
    if use_mlm_chunking:
        load_mlm_scorer(model_name=mlm_model_name, device=mlm_device)

    # 6) chunking
    caption_transcript = build_caption_transcript(
        sentence_segments,
        max_chars=max_chars,
        max_duration=max_duration,
        min_duration=min_duration
    )

    with open(os.path.join(folder, 'transcript.json'), 'w', encoding='utf-8') as f:
        json.dump(caption_transcript, f, indent=4, ensure_ascii=False)

    with open(os.path.join(folder, 'transcript_sentences.json'), 'w', encoding='utf-8') as f:
        simple_sentences = [{
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "speaker": s.get("speaker", "SPEAKER_00")
        } for s in sentence_segments]
        json.dump(simple_sentences, f, indent=4, ensure_ascii=False)

    logger.info(f'Transcribed {wav_path} successfully, saved transcript.json + transcript_sentences.json')

    generate_speaker_audio(folder, sentence_segments)
    return True


def generate_speaker_audio(folder, transcript):
    wav_path = os.path.join(folder, 'audio_vocals.wav')
    audio_data, samplerate = librosa.load(wav_path, sr=24000)

    speaker_dict = dict()
    length = len(audio_data)
    delay = 0.05

    for segment in transcript:
        start = max(0, int((segment['start'] - delay) * samplerate))
        end = min(int((segment['end'] + delay) * samplerate), length)

        speaker_segment_audio = audio_data[start:end]
        spk = segment.get("speaker", "SPEAKER_00")
        speaker_dict[spk] = np.concatenate((speaker_dict.get(spk, np.zeros((0,))), speaker_segment_audio))

    speaker_folder = os.path.join(folder, 'SPEAKER')
    if not os.path.exists(speaker_folder):
        os.makedirs(speaker_folder)

    for speaker, audio in speaker_dict.items():
        speaker_file_path = os.path.join(speaker_folder, f"{speaker}.wav")
        save_wav(audio, speaker_file_path)


def transcribe_all_audio_under_folder(folder,
                                     model_name: str = 'large',
                                     download_root='models/ASR/whisper',
                                     device='auto',
                                     batch_size=4,
                                     diarization=True,
                                     min_speakers=None,
                                     max_speakers=None):
    for root, dirs, files in os.walk(folder):
        if 'audio_vocals.wav' in files and 'transcript.json' not in files:
            transcribe_audio(
                root,
                model_name=model_name,
                download_root=download_root,
                device=device,
                batch_size=batch_size,
                diarization=diarization,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                use_cadence_sat=True,
                cadence_model_name="Cadence",
                cadence_model_path=None,
                sat_model_name="sat-12l-sm",
                use_mlm_chunking=True,
                mlm_model_name="roberta-base",
                mlm_device="cpu"
            )
    return f'Transcribed all audio under {folder}'


if __name__ == '__main__':
    transcribe_all_audio_under_folder(
        'youdub/videos_bestf111/RelentX/20250407 How to Fix Your Entire Life in 1 Day Do or Die'
    )
