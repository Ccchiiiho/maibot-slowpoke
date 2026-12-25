"""火星检测特征提取、URL 规范化、感知哈希距离与向量运算（零额外依赖）。"""

from __future__ import annotations

from array import array
import math
import re
from typing import Any, Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_URL_RE = re.compile(r"https?://[^\s<>\"'\]）)】]+", re.I)
_BILI_BV_RE = re.compile(r"\b(BV1[0-9A-Za-z]{9})\b")
_BILI_AV_RE = re.compile(r"(?:bilibili\.com/video/|(?<![a-zA-Z0-9]))av(\d{4,12})\b", re.I)
_X_STATUS_RE = re.compile(
    r"(?:twitter\.com|x\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com)/[^/\s]+/status/(\d{10,22})",
    re.I,
)
_ZHIHU_Q_RE = re.compile(r"zhihu\.com/question/(\d+)(?:/answer/(\d+))?", re.I)
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")

_TRACKING_PARAM_PREFIXES = ("utm_", "spm", "vd_source", "share_", "buvid", "is_story_h5")
_TRACKING_PARAM_EXACT = frozenset(
    {
        "s",
        "t",
        "si",
        "from",
        "from_spmid",
        "mid",
        "ref",
        "ref_src",
        "ref_url",
        "fbclid",
        "gclid",
        "feature",
        "pp",
        "source",
        "share_from",
        "share_medium",
        "share_plat",
        "share_session_id",
        "share_source",
        "share_tag",
        "timestamp",
        "unique_k",
        "up_id",
    }
)

_COMMAND_HEADS = frozenset(
    {
        "闭嘴",
        "潜水",
        "张嘴",
        "唤醒",
        "潜水状态",
        "识图状态",
        "精翻",
        "mute",
        "dormant",
        "wake",
    }
)

_FILLER_RE = re.compile(
    r"^(?:[哈呵嘿嘻呜哇哦噢啊额呃嗯草艹绷典孝乐急寄麻好行吧懂妙赞顶冲\s！!。.~～…？?]"
    r"|卧槽|我草|我靠|我去|牛逼|牛批|厉害|确实|笑死|离谱|太草了|抽象|nb|6+|233+|www+|lol|lmao|xd|ok|okay|yes|no|\+1)+$",
    re.I,
)
_PLACEHOLDER_ONLY_RE = re.compile(r"^(?:\[(?:图片|表情包|动画表情|语音|视频|文件)(?:[：:,，][^\]]*)?\]\s*)+$")
_WHITESPACE_RE = re.compile(r"\s+")
_AT_PREFIX_RE = re.compile(r"^(?:@|＠)\S+\s*")
_AT_INLINE_RE = re.compile(r"@<[^<>\n:]+:\d+>|@[^@\n（）\s]+（\d+）")


def strip_at_mentions(text: str) -> str:
    cleaned = _AT_INLINE_RE.sub("", str(text or ""))
    while True:
        updated = _AT_PREFIX_RE.sub("", cleaned.strip())
        if updated == cleaned.strip():
            break
        cleaned = updated
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


_MARS_COMMAND_RE = re.compile(r"^[/／]?火星救援(?:\s*(?:开启|关闭))?$")


def looks_like_command(text: str) -> bool:
    cleaned = strip_at_mentions(text)
    if not cleaned:
        return False
    if is_mars_command(cleaned):
        return True
    if cleaned.startswith(("/", "／")):
        head = cleaned.lstrip("/／").strip().split(None, 1)[0].lower() if cleaned.lstrip("/／").strip() else ""
        return bool(head)
    head = cleaned.split(None, 1)[0].lower()
    return head in _COMMAND_HEADS


def is_mars_command(text: str) -> bool:
    cleaned = strip_at_mentions(text).strip()
    if not cleaned:
        return False
    return bool(_MARS_COMMAND_RE.fullmatch(cleaned))


def is_filler_text(text: str) -> bool:
    cleaned = strip_at_mentions(text)
    if not cleaned:
        return True
    if _PLACEHOLDER_ONLY_RE.fullmatch(cleaned):
        return True
    return bool(_FILLER_RE.fullmatch(cleaned))


def extract_sender_plain_text(message: dict[str, Any]) -> str:
    """只提取用户本人发出的纯文本（不含引用正文与图片描述占位）。"""
    raw = message.get("raw_message")
    if isinstance(raw, list) and raw:
        parts: list[str] = []
        for item in raw:
            if isinstance(item, dict) and str(item.get("type") or "").lower() == "text":
                data = item.get("data")
                if isinstance(data, str) and data:
                    parts.append(data)
        joined = _WHITESPACE_RE.sub(" ", "".join(parts)).strip()
        if joined:
            return joined
        if any(
            isinstance(item, dict) and str(item.get("type") or "").lower() in {"image", "emoji", "forward", "reply"}
            for item in raw
        ):
            return ""
    fallback = _WHITESPACE_RE.sub(" ", str(message.get("processed_plain_text") or "")).strip()
    if _PLACEHOLDER_ONLY_RE.fullmatch(fallback):
        return ""
    return fallback


def has_image_segments(message: dict[str, Any]) -> bool:
    raw = message.get("raw_message")
    if not isinstance(raw, list):
        return False
    for item in raw:
        if isinstance(item, dict) and str(item.get("type") or "").lower() == "image":
            return True
    return False


def is_emoji_only_message(message: dict[str, Any]) -> bool:
    raw = message.get("raw_message")
    if not isinstance(raw, list) or not raw:
        return False
    has_emoji = False
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "").lower()
        if kind == "emoji":
            has_emoji = True
        elif kind == "text" and str(item.get("data") or "").strip():
            return False
        elif kind == "image":
            return False
    return has_emoji


def normalize_url(raw_url: str) -> str:
    """将常见资讯/视频/社媒链接归一化为稳定键。"""
    cleaned = str(raw_url or "").strip().rstrip(".,;:!?，。；：！？)）】]》\"'")
    if not cleaned:
        return ""

    x_match = _X_STATUS_RE.search(cleaned)
    if x_match:
        return f"x:{x_match.group(1)}"

    bv_match = _BILI_BV_RE.search(cleaned)
    if bv_match:
        return f"bili:{bv_match.group(1)}"

    av_match = _BILI_AV_RE.search(cleaned)
    if av_match:
        return f"bili:av{av_match.group(1)}"

    zh_match = _ZHIHU_Q_RE.search(cleaned)
    if zh_match:
        q_id, a_id = zh_match.group(1), zh_match.group(2)
        return f"zhihu:q{q_id}/a{a_id}" if a_id else f"zhihu:q{q_id}"

    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return ""

    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m.") and host not in ("m.weibo.cn",):
        host = host[2:]
    path = re.sub(r"/+", "/", parsed.path or "/").rstrip("/") or "/"

    kept_params = []
    for k, v in parse_qsl(parsed.query, keep_blank_values=False):
        kl = k.lower()
        if kl in _TRACKING_PARAM_EXACT or any(kl.startswith(p) for p in _TRACKING_PARAM_PREFIXES):
            continue
        kept_params.append((k, v))
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse(("https", host, path, "", query, ""))


def extract_normalized_urls(text: str) -> list[str]:
    """提取正文中的归一化 URL 及裸 BV 号（去重保序）。"""
    raw = str(text or "")
    if not raw:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def _add(key: str) -> None:
        if key and key not in seen:
            seen.add(key)
            found.append(key)

    for match in _URL_RE.finditer(raw):
        _add(normalize_url(match.group(0)))
    for match in _BILI_BV_RE.finditer(raw):
        _add(f"bili:{match.group(1)}")
    return found


def hamming_distance_hex(h1: str, h2: str) -> int:
    """计算两个 16 位十六进制 64 位 dHash 的汉明距离；非法输入返回 64。"""
    a = str(h1 or "").strip().lower()
    b = str(h2 or "").strip().lower()
    if not (_HEX16_RE.fullmatch(a) and _HEX16_RE.fullmatch(b)):
        return 64
    return (int(a, 16) ^ int(b, 16)).bit_count()


def build_semantic_index_text(
    plain_text: str,
    image_digests: Sequence[Any],
    skip_categories: Iterable[str] = (),
    *,
    min_text_length: int = 12,
    min_image_description_length: int = 15,
    max_chars: int = 900,
) -> str:
    """组装供 Embedding 粗召回使用的语义文本（同时兼容标准 MaiBot 图转文与带【分类】标签的图转文）。

    规则：
    - 若图片描述带 `【分类】` 标签且命中 `skip_categories`（如 插图/COS/壁纸/梗图/照片），则跳过向量索引；
    - 标准 MaiBot 默认无标签描述或其他分类，只要描述有效字数满足门槛即可入向量索引。
    """
    excluded_cats = {str(c or "").strip().lower() for c in skip_categories if str(c or "").strip()}
    cleaned_text = strip_at_mentions(plain_text)
    if is_filler_text(cleaned_text):
        cleaned_text = ""

    img_parts: list[str] = []
    for item in image_digests:
        if isinstance(item, dict):
            if item.get("is_banned") or item.get("is_refused"):
                continue
            cat = str(item.get("category") or "").strip()
            desc = str(item.get("body_description") or item.get("description") or "").strip()
        else:
            if getattr(item, "is_banned", False) or getattr(item, "is_refused", False):
                continue
            cat = str(getattr(item, "category", "") or "").strip()
            desc = str(getattr(item, "body_description", "") or getattr(item, "description", "") or "").strip()

        if cat and cat.lower() in excluded_cats:
            continue
        if len(desc) < min_image_description_length:
            continue
        prefix = f"[{cat}] " if cat else ""
        img_parts.append(f"{prefix}{desc[:320]}")

    if img_parts:
        pieces = []
        if cleaned_text:
            pieces.append(f"配文：{cleaned_text[:240]}")
        pieces.append("图内容：" + "；".join(img_parts[:2]))
        return " | ".join(pieces)[:max_chars]

    # 纯文本：去掉裸 URL 后仍需满足长度门槛，避免短水群污染向量索引
    text_no_url = _WHITESPACE_RE.sub(" ", _URL_RE.sub("", cleaned_text)).strip()
    if len(text_no_url) < min_text_length:
        return ""
    return cleaned_text[:max_chars]


def build_display_summary(
    plain_text: str,
    image_digests: Sequence[Any],
    urls: Sequence[str],
    *,
    max_chars: int = 240,
) -> str:
    """构造供 Decision 与人设吐槽使用的紧凑内容摘要（不含敏感原文或长全文）。"""
    cleaned_text = strip_at_mentions(plain_text)
    parts: list[str] = []
    if cleaned_text and not is_filler_text(cleaned_text):
        parts.append(cleaned_text[:140])
    for item in image_digests[:2]:
        if isinstance(item, dict):
            if item.get("is_banned") or item.get("is_refused"):
                continue
            cat = str(item.get("category") or "").strip()
            desc = str(item.get("body_description") or item.get("description") or "").strip()
        else:
            if getattr(item, "is_banned", False) or getattr(item, "is_refused", False):
                continue
            cat = str(getattr(item, "category", "") or "").strip()
            desc = str(getattr(item, "body_description", "") or getattr(item, "description", "") or "").strip()
        if desc:
            prefix = f"[{cat}]" if cat else ""
            parts.append(f"{prefix}{desc[:120]}")
    if not parts and urls:
        parts.append(f"链接({urls[0][:80]})")
    summary = " / ".join(parts).strip()
    return summary[:max_chars]


def pack_vector(vec: Sequence[float]) -> bytes:
    """将浮点向量归一化并压缩为 float32 二进制块。"""
    arr = array("f", (float(v) for v in vec))
    norm = math.sqrt(sum(x * x for x in arr))
    if norm > 0.0:
        inv = 1.0 / norm
        for idx in range(len(arr)):
            arr[idx] *= inv
    return arr.tobytes()


def unpack_vector(blob: bytes | None) -> array:
    if not blob:
        return array("f")
    arr = array("f")
    arr.frombytes(blob)
    return arr


def dot_normalized(a: Sequence[float], b: Sequence[float]) -> float:
    """计算已 L2 归一化向量的余弦相似度。"""
    if not a or len(a) != len(b):
        return 0.0
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return float(total)


def format_elapsed_zh(seconds: float) -> str:
    """将时间间隔格式化为自然的中文表述。"""
    sec = max(0, int(seconds))
    if sec < 60:
        return f"{sec} 秒前"
    minutes = sec // 60
    if minutes < 60:
        return f"{minutes} 分钟前"
    hours = minutes // 60
    rem_min = minutes % 60
    if hours < 24:
        return f"{hours} 小时前" if rem_min < 15 else f"{hours} 小时 {rem_min} 分钟前"
    days = hours // 24
    rem_hours = hours % 24
    if days < 7 and rem_hours >= 3:
        return f"{days} 天 {rem_hours} 小时前"
    return f"{days} 天前"
