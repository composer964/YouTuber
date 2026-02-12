"""
Fixed Hybrid TID selector (v3)
- Embedding cosine similarity (SentenceTransformers)
- + keyword overlap bonus
- + intent priors (e.g., motivational speech -> 124/209)
- - penalties (e.g., dance-only hints when tags not about dance)
- + reject option (return None when confidence is low)

Install:
  pip install -U sentence-transformers numpy

Optional better CN models (try one):
  BAAI/bge-m3
  moka-ai/m3e-base
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional
import math
import numpy as np

from sentence_transformers import SentenceTransformer


# ----------------------------
# 1) bilibili_tid dict
# ----------------------------
bilibili_tid: Dict[str, Dict[str, int]] = {
    "动画": {
        "MAD·AMV": 24,
        "MMD·3D": 25,
        "综合": 27,
        "短片·手书·配音": 47,
        "特摄": 86,
        "手办·模玩": 210,
        "完结动画": 32,
    },
    # "国创": {"国产动画": 153, "国产原创相关": 168, "布袋戏": 169, "资讯": 170, "动态漫·广播剧": 195},
    # "音乐": {"原创音乐": 28, "音乐现场": 29, "VOCALOID·UTAU": 30, "翻唱": 31, "演奏": 59, "音乐综合": 130, "MV": 193, "电音": 194},
    # "舞蹈": {"宅舞": 20, "舞蹈综合": 154, "舞蹈教程": 156, "街舞": 198, "明星舞蹈": 199, "中国舞": 200},
    # "游戏": {"单机游戏": 17, "Mugen": 19, "网络游戏": 65, "GMV": 121, "音游": 136, "电子竞技": 171, "手机游戏": 172, "桌游棋牌": 173},
    "知识": {"野生技术协会": 122, "社科人文": 124, "科学科普": 201, "财经": 207, "校园学习": 208, "职业职场": 209},
    "数码": {"手机平板": 95, "电脑装机": 189, "摄影摄像": 190, "影音智能": 191},
    "生活": {"日常": 21, "动物圈": 75, "美食圈": 76, "搞笑": 138, "手工": 161, "绘画": 162, "运动": 163, "其他": 174, "汽车": 176},
    "资讯": {"热点": 203, "环球": 204, "社会": 205, "综合": 206},
    # "影视": {"短片": 85, "影视杂谈": 182, "影视剪辑": 183, "预告·资讯": 184},
    # "纪录片": {"人文·历史": 37, "科学·探索·自然": 178, "军事": 179, "社会·美食·旅行": 180},
    # "电影": {"其他国家": 83, "欧美电影": 145, "日本电影": 146, "华语电影": 147},
}


# ----------------------------
# 2) Alias corpora (keep concise)
# ----------------------------
CATEGORY_KW: Dict[str, List[str]] = {
    "动画": ["动画", "二次元", "ACG"],
    "番剧": ["番剧", "新番", "追番"],
    "国创": ["国创", "国漫", "国产动画"],
    "音乐": ["音乐", "歌曲", "现场"],
    "舞蹈": ["舞蹈", "编舞"],
    "游戏": ["游戏", "攻略", "电竞"],
    "知识": ["知识", "科普", "学习"],
    "数码": ["数码", "科技", "评测"],
    "生活": ["生活", "vlog", "日常"],
    "鬼畜": ["鬼畜", "整活", "二创"],
    "时尚": ["时尚", "穿搭", "变美"],
    "资讯": ["资讯", "新闻", "热点"],
    "娱乐": ["娱乐", "综艺", "明星"],
    "影视": ["影视", "电影", "电视剧"],
    "纪录片": ["纪录片", "纪实", "探索"],
    "电影": ["电影", "影评"],
    "电视剧": ["电视剧", "剧情"],
}

SUBCAT_KW: Dict[Tuple[str, str], List[str]] = {
    ("时尚", "健身"): ["健身", "核心训练", "腹肌", "燃脂", "塑形", "力量训练", "居家健身", "平板支撑"],
    ("生活", "运动"): ["运动", "训练", "体能", "热身", "拉伸", "跑步", "健身"],
    ("知识", "职业职场"): ["职场", "成长", "自我提升", "效率", "工作方法", "沟通", "面试", "简历"],
    ("知识", "社科人文"): ["人文", "心理", "思考", "观点", "人生感悟", "励志", "演讲", "成长"],
    ("影视", "影视剪辑"): ["剪辑", "混剪", "片段", "高燃", "卡点"],
    ("影视", "影视杂谈"): ["影评", "解析", "杂谈", "盘点", "解说"],
    # 你也可以继续补其他分区的关键词（越贴近你的 tag 分布越好）
}


# ----------------------------
# 3) Stopwords + heuristics
# ----------------------------
STOPWORDS = {
    "教程", "教学", "入门", "讲解", "指南", "干货",
    "技巧", "分享", "盘点", "推荐", "杂谈", "综合", "资讯", "记录",
    "体验", "上手", "评测", "测评",
    # 注意：不要把“演讲/励志/人生感悟”当 stopwords
}

DANCE_HINTS = {"街舞", "宅舞", "kpop", "hiphop", "breaking", "popping", "locking", "freestyle", "舞见", "编舞"}

FITNESS_ANCHORS = {"平板支撑", "核心", "核心训练", "腹肌", "燃脂", "塑形", "力量训练", "居家健身", "健身"}

MOTIVATION_ANCHORS = {
    "励志", "励志演讲", "演讲", "演说", "speech",
    "自我提升", "改变人生", "成功法则", "不惧失败",
    "人生感悟", "每日激励", "逆袭", "不躺平", "高燃", "开挂",
}

CLIP_HINTS = {"剪辑", "混剪", "片段", "电影", "影视", "预告", "卡点", "AMV"}


# ----------------------------
# 4) Utils
# ----------------------------
def _dedup_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        x = (x or "").strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _split_tokens(text: str) -> List[str]:
    seps = ["·", "-", "—", "/", " ", "｜", "|", "・", "－", "—"]
    tokens = [text.strip()]
    for sep in seps:
        tmp: List[str] = []
        for t in tokens:
            tmp.extend([p.strip() for p in t.split(sep) if p.strip()])
        tokens = tmp
    return _dedup_keep_order(tokens)


def _filter_stopwords(words: List[str]) -> List[str]:
    out: List[str] = []
    for w in words:
        w = (w or "").strip()
        if not w or w in STOPWORDS:
            continue
        out.append(w)
    return _dedup_keep_order(out)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return vec if n == 0.0 else (vec / n)


def overlap_score(tags: List[str], alias_words: Iterable[str]) -> int:
    """Substring hit count: alias word appears in concatenated tag text => +1."""
    t = " ".join(tags)
    score = 0
    for w in alias_words:
        if len(w) >= 2 and w in t:
            score += 1
    return score


def make_aliases_v3(tid_dict: Dict[str, Dict[str, int]]) -> Dict[int, List[str]]:
    """Build aliases per tid, removing generic stopwords and avoiding duplicate spam."""
    aliases: Dict[int, List[str]] = {}
    for cat, submap in tid_dict.items():
        for sub, tid in submap.items():
            words: List[str] = []
            words.append(cat)
            words.append(sub)
            words.extend(_split_tokens(sub))
            words.extend(CATEGORY_KW.get(cat, []))
            words.extend(SUBCAT_KW.get((cat, sub), []))
            words = _dedup_keep_order(words)
            words = _filter_stopwords(words)
            aliases[tid] = words
    return aliases


@dataclass(frozen=True)
class Candidate:
    tid: int
    category: str
    subcategory: str
    text: str
    alias_words: Tuple[str, ...]


def flatten_candidates(
    tid_dict: Dict[str, Dict[str, int]],
    aliases: Dict[int, List[str]],
) -> List[Candidate]:
    candidates: List[Candidate] = []
    for cat, submap in tid_dict.items():
        for sub, tid in submap.items():
            aw = aliases.get(tid, [])
            text = " ".join(_dedup_keep_order([cat, sub] + aw))
            candidates.append(Candidate(tid=tid, category=cat, subcategory=sub, text=text, alias_words=tuple(aw)))
    return candidates


# ----------------------------
# 5) Selector with priors + reject option
# ----------------------------
class TidSelector:
    def __init__(
        self,
        tid_dict: Dict[str, Dict[str, int]],
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.tid_dict = tid_dict
        self.model = SentenceTransformer(model_name)

        self.aliases = make_aliases_v3(tid_dict)
        self.candidates = flatten_candidates(tid_dict, self.aliases)

        self._cand_vecs: Optional[np.ndarray] = None

    def _ensure_candidate_vectors(self) -> None:
        if self._cand_vecs is None:
            texts = [c.text for c in self.candidates]
            self._cand_vecs = self.model.encode(texts, normalize_embeddings=True)

    def _intent_priors(self, tags: List[str]) -> Dict[int, float]:
        """
        Return per-tid additive boosts based on tag intent.
        You can tune these weights.
        """
        t = " ".join(tags).lower()

        has_fitness = any(a.lower() in t for a in FITNESS_ANCHORS)
        has_motivation = any(a.lower() in t for a in MOTIVATION_ANCHORS)
        has_clip = any(a.lower() in t for a in CLIP_HINTS)

        priors: Dict[int, float] = {}

        # Fitness intent -> boost 164/163
        if has_fitness:
            priors[164] = priors.get(164, 0.0) + 0.12
            priors[163] = priors.get(163, 0.0) + 0.10

        # Motivational speech intent:
        # default: prefer knowledge categories (124/209)
        if has_motivation:
            priors[124] = priors.get(124, 0.0) + 0.12   # 知识/社科人文
            priors[209] = priors.get(209, 0.0) + 0.12   # 知识/职业职场
            priors[174] = priors.get(174, 0.0) + 0.05   # 生活/其他（兜底）
            # if also clip hints, allow 影视剪辑/影视杂谈 to compete
            if has_clip:
                priors[183] = priors.get(183, 0.0) + 0.08
                priors[182] = priors.get(182, 0.0) + 0.06
            else:
                # if clearly "演讲" but no clip hints, slightly penalize pure clip category
                priors[183] = priors.get(183, 0.0) - 0.08

        return priors

    def rank(
        self,
        tags: List[str],
        top_k: int = 8,
        alpha: float = 0.07,   # keyword overlap bonus weight
        beta: float = 0.10,    # dance penalty weight
        debug: bool = False,
    ) -> List[Tuple[Candidate, float]]:
        if not tags:
            return []

        self._ensure_candidate_vectors()
        assert self._cand_vecs is not None

        # Filter generic words in tags to reduce drift toward "教程/入门"
        tags_filtered = [t for t in tags if t not in STOPWORDS]
        tag_vecs = self.model.encode(tags_filtered or tags, normalize_embeddings=True)
        q_vec = l2_normalize(tag_vecs.mean(axis=0))

        base_scores = self._cand_vecs @ q_vec

        tags_text = " ".join(tags).lower()
        priors = self._intent_priors(tags)

        results: List[Tuple[Candidate, float]] = []
        for cand, base in zip(self.candidates, base_scores):
            ov = overlap_score(tags, cand.alias_words)
            bonus = alpha * math.log1p(ov)

            # Dance penalty: strong dance hints in candidate but tags not mentioning dance
            cand_text_l = cand.text.lower()
            dance_pen = 0.0
            if any(h in cand_text_l for h in DANCE_HINTS) and not any(h in tags_text for h in DANCE_HINTS):
                dance_pen = beta

            prior = priors.get(cand.tid, 0.0)
            final = float(base + bonus + prior - dance_pen)

            if debug:
                print(
                    f"{cand.tid} {cand.category}/{cand.subcategory} "
                    f"base={float(base):.3f} ov={ov} bonus={bonus:.3f} "
                    f"prior={prior:.3f} pen={dance_pen:.3f} => {final:.3f} "
                    f"text='{cand.text}'"
                )

            results.append((cand, final))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[: max(1, top_k)]

    def pick_best_tid(
        self,
        tags: List[str],
        # reject option (avoid forced wrong classification)
        min_score: float = 0.58,
        min_margin: float = 0.06,
        **rank_kwargs,
    ) -> Optional[int]:
        ranked = self.rank(tags, top_k=2, **rank_kwargs)
        if not ranked:
            return None
        (c1, s1) = ranked[0]
        s2 = ranked[1][1] if len(ranked) > 1 else -1.0

        # Reject if not confident
        if s1 < min_score or (s1 - s2) < min_margin:
            return None
        return c1.tid


# selector = TidSelector(bilibili_tid, model_name="paraphrase-multilingual-MiniLM-L12-v2")

# ----------------------------
# 6) Demo
# ----------------------------




TidSelector1 = TidSelector(bilibili_tid, model_name="paraphrase-multilingual-MiniLM-L12-v2")

if __name__ == "__main__":
    # You can try better CN models:
    # model_name = "BAAI/bge-m3"
    # model_name = "moka-ai/m3e-base"

    # Example 1: fitness tags
    tags1 = [
        "平板支撑", "平板支撑错误", "核心训练", "健身", "居家健身",
        "腹肌训练", "如何平板支撑", "平板支撑姿势", "运动",
        "训练技巧", "健身教学", "燃脂", "塑形", "平板支撑入门", "核心力量",
    ]
    print("\n=== Fitness ===")
    ranked1 = TidSelector1.rank(tags1, top_k=8, debug=False)
    print(ranked1[0][0])
  #   for cand, score in ranked1:
  #       print(f"{score:.4f}  TID={cand.tid:<4}  {cand.category}/{cand.subcategory}")
  #   best1 = selector.pick_best_tid(tags1)
  #   print("Best =>", best1)
  #
  #   # Example 2: motivation speech tags (your case)
  #   tags2 =  [
  #   "人生重置",
  #   "自我提升",
  #   "24小时挑战",
  #   "告别摆烂",
  #   "自律"
  # ]
  #   print("\n=== Motivation speech ===")
  #   ranked2 = selector.rank(tags2, top_k=8, debug=False)
  #   for cand, score in ranked2:
  #       print(f"{score:.4f}  TID={cand.tid:<4}  {cand.category}/{cand.subcategory}")
  #   best2 = selector.pick_best_tid(tags2, min_score=0.58, min_margin=0.06)
  #   print("Best =>", best2, "(None means 'no confident match')")