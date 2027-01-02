"""火星检测特征提取、URL 规范化、感知哈希距离与向量运算（零额外依赖）。"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Iterable, Optional, Sequence
import unicodedata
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
        "bbid",
        "ts",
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


_INJECTED_MEDIA_BLOCK_RE = re.compile(
    r"(?:^|\n)\s*\[(?:B站视频信息|B站官方AI总结|抖音视频信息|抖音视频AI总结|视频简介)(?:[：:]|\])",
    re.I,
)
_REPLY_PREFIX_RE = re.compile(r"^\s*\[回复了?[^\n]{0,400}?\]\s*")


@dataclass(frozen=True)
class ReplyContext:
    """入站消息的引用（reply）元信息。"""

    is_reply: bool = False
    target_message_id: str = ""
    target_content: str = ""


def extract_reply_context(message: dict[str, Any]) -> ReplyContext:
    """提取消息是否引用了历史消息，以及被引用消息 ID 与原文摘要。"""
    if not isinstance(message, dict):
        return ReplyContext()
    is_reply = False
    target_id = ""
    target_content = ""

    raw = message.get("raw_message")
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict) or str(item.get("type") or "").lower() != "reply":
                continue
            is_reply = True
            data = item.get("data")
            if isinstance(data, dict):
                target_id = str(
                    data.get("target_message_id")
                    or data.get("message_id")
                    or data.get("id")
                    or ""
                ).strip()
                target_content = str(
                    data.get("target_message_content")
                    or item.get("target_message_content")
                    or ""
                ).strip()
            else:
                target_id = str(data or item.get("target_message_id") or "").strip()
                target_content = str(item.get("target_message_content") or "").strip()
            break

    if not target_id:
        top_reply = message.get("reply_to")
        if isinstance(top_reply, (str, int)) and str(top_reply).strip():
            is_reply = True
            target_id = str(top_reply).strip()
        elif isinstance(message.get("reply"), dict):
            rmap = message["reply"]
            tid = str(rmap.get("target_message_id") or rmap.get("message_id") or rmap.get("id") or "").strip()
            if tid:
                is_reply = True
                target_id = tid

    if not is_reply and not (isinstance(raw, list) and raw):
        proc = str(message.get("processed_plain_text") or "")
        if _REPLY_PREFIX_RE.match(proc):
            is_reply = True

    return ReplyContext(
        is_reply=is_reply,
        target_message_id=target_id,
        target_content=target_content,
    )


def _strip_reply_injected_summary(text: str) -> str:
    """剥离第三方内容解析插件在引用消息末尾误追加的视频信息/简介注入块。"""
    if not text:
        return ""
    match = _INJECTED_MEDIA_BLOCK_RE.search(text)
    if match is None:
        return text
    return text[: match.start()].strip()


def extract_sender_plain_text(message: dict[str, Any]) -> str:
    """只提取用户本人发出的纯文本（不含引用正文、图片描述占位及引用消息中外部插件回灌的视频解析块）。"""
    reply_ctx = extract_reply_context(message)
    raw = message.get("raw_message")
    if isinstance(raw, list) and raw:
        parts: list[str] = []
        for item in raw:
            if isinstance(item, dict) and str(item.get("type") or "").lower() == "text":
                data = item.get("data")
                if isinstance(data, str) and data:
                    if reply_ctx.is_reply:
                        data = _strip_reply_injected_summary(data)
                        if not data:
                            continue
                    parts.append(data)
        joined = _WHITESPACE_RE.sub(" ", "".join(parts)).strip()
        if joined:
            return joined
        if any(
            isinstance(item, dict) and str(item.get("type") or "").lower() in {"image", "emoji", "forward", "reply"}
            for item in raw
        ):
            return ""
    fallback = str(message.get("processed_plain_text") or "")
    if reply_ctx.is_reply:
        fallback = _REPLY_PREFIX_RE.sub("", fallback)
        fallback = _strip_reply_injected_summary(fallback)
    fallback = _WHITESPACE_RE.sub(" ", fallback).strip()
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


def has_forward_segments(message: dict[str, Any]) -> bool:
    raw = message.get("raw_message")
    if not isinstance(raw, list):
        return False
    for item in raw:
        if isinstance(item, dict) and str(item.get("type") or "").lower() == "forward":
            return True
    return False


_FORWARD_NOISE_RE = re.compile(r"[\W_]+")
_FORWARD_XML_ONLY_RE = re.compile(r"^\[(?:xml|json|卡片|小程序|表情|动画表情|语音|视频|文件)\]$", re.I)


@dataclass(frozen=True)
class ForwardDigest:
    """合并转发聊天记录的规范化指纹、节点哈希集合与可读摘要。"""

    fingerprint: str
    node_hashes: tuple[str, ...]
    summary_text: str
    analysis_text: str
    urls: tuple[str, ...]
    image_hashes: tuple[str, ...]
    node_count: int


def _normalize_forward_text(text: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", str(text or "")).strip())
    return cleaned


def _collect_forward_nodes(
    segments: Any,
    out_nodes: list[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    *,
    depth: int = 0,
    max_depth: int = 4,
    max_nodes: int = 80,
) -> None:
    if depth > max_depth or not isinstance(segments, list) or len(out_nodes) >= max_nodes:
        return
    for seg in segments:
        if len(out_nodes) >= max_nodes or not isinstance(seg, dict):
            continue
        if str(seg.get("type") or "").lower() != "forward":
            continue
        nodes = seg.get("data")
        if not isinstance(nodes, list):
            continue
        for node in nodes:
            if len(out_nodes) >= max_nodes or not isinstance(node, dict):
                continue
            content = node.get("content")
            if not isinstance(content, list):
                continue
            sender = str(
                node.get("user_cardname") or node.get("user_nickname") or node.get("user_id") or ""
            ).strip()
            text_parts: list[str] = []
            img_hashes: list[str] = []
            img_descs: list[str] = []
            nested_forwards: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("type") or "").lower()
                if kind == "text":
                    txt = str(item.get("data") or "").strip()
                    if txt:
                        text_parts.append(txt)
                elif kind == "image":
                    h = str(item.get("hash") or item.get("image_hash") or "").strip().lower()
                    data = item.get("data")
                    if not h and isinstance(data, dict):
                        h = str(data.get("hash") or data.get("image_hash") or "").strip().lower()
                    if h:
                        img_hashes.append(h)
                    if isinstance(data, str):
                        clean_desc = _normalize_forward_text(data)
                        if clean_desc and not _PLACEHOLDER_ONLY_RE.fullmatch(clean_desc):
                            img_descs.append(clean_desc[:240])
                elif kind == "at":
                    data = item.get("data")
                    if isinstance(data, dict):
                        target = str(
                            data.get("target_user_cardname")
                            or data.get("target_user_nickname")
                            or data.get("target_user_id")
                            or ""
                        ).strip()
                        if target:
                            text_parts.append(f"@{target}")
                elif kind == "forward":
                    nested_forwards.append(item)

            joined_text = _normalize_forward_text(" ".join(text_parts))
            dedup_imgs = tuple(dict.fromkeys(img_hashes))
            dedup_descs = tuple(dict.fromkeys(img_descs))
            dedup_urls = tuple(extract_normalized_urls(joined_text))
            if joined_text or dedup_imgs or dedup_descs:
                out_nodes.append((sender, joined_text, dedup_imgs, dedup_descs, dedup_urls))
            if nested_forwards:
                _collect_forward_nodes(
                    nested_forwards,
                    out_nodes,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                )


def extract_forward_digest(message: dict[str, Any]) -> Optional[ForwardDigest]:
    """从消息的 forward 组件递归提取稳定内容指纹与摘要；无有效节点时返回 None。"""
    raw = message.get("raw_message")
    if not isinstance(raw, list) or not raw:
        return None
    collected: list[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    _collect_forward_nodes(raw, collected)
    if not collected:
        return None

    canonical_bundle_parts: list[str] = []
    meaningful_node_hashes: list[str] = []
    seen_node_hashes: set[str] = set()
    all_urls: list[str] = []
    seen_urls: set[str] = set()
    all_imgs: list[str] = []
    seen_imgs: set[str] = set()
    display_lines: list[str] = []

    for sender, text, imgs, img_descs, urls in collected:
        for u in urls:
            if u not in seen_urls:
                seen_urls.add(u)
                all_urls.append(u)
        for h in imgs:
            if h not in seen_imgs:
                seen_imgs.add(h)
                all_imgs.append(h)

        is_xml_placeholder = bool(text and _FORWARD_XML_ONLY_RE.fullmatch(text))
        compact_text = "" if is_xml_placeholder else _FORWARD_NOISE_RE.sub("", text.casefold())
        sig_parts: list[str] = []
        if compact_text:
            sig_parts.append(f"t:{compact_text}")
        if imgs:
            sig_parts.append("i:" + ",".join(sorted(imgs)))
        if sig_parts:
            node_sig = "|".join(sig_parts)
            canonical_bundle_parts.append(node_sig)
            if len(compact_text) >= 6 or imgs or urls:
                nh = hashlib.sha256(node_sig.encode("utf-8")).hexdigest()[:16]
                # ≥14 字长句加 l: 前缀，支持嵌套转发被客户端折成 [xml] 后仅靠外层长句仍可精准命中
                token = f"l:{nh}" if len(compact_text) >= 14 else nh
                if token not in seen_node_hashes:
                    seen_node_hashes.add(token)
                    meaningful_node_hashes.append(token)

        line_body = text
        if img_descs:
            img_tag = " ".join(f"[图片：{d[:200]}]" for d in img_descs[:2])
            line_body = f"{line_body} {img_tag}".strip() if line_body else img_tag
        elif imgs:
            img_tag = f"[图片×{len(imgs)}]" if len(imgs) > 1 else "[图片]"
            line_body = f"{line_body} {img_tag}".strip() if line_body else img_tag
        if line_body and not is_xml_placeholder:
            prefix = f"{sender}：" if sender else ""
            display_lines.append(f"{prefix}{line_body[:240]}")

    if not canonical_bundle_parts:
        return None
    # 至少有 1 个有实质文本/图片/链接的有效节点，避免纯 "[xml]" 噪点入库
    if not meaningful_node_hashes and sum(len(p) for p in canonical_bundle_parts) < 8:
        return None

    if len(meaningful_node_hashes) > 40:
        kept_nodes = tuple(dict.fromkeys([*meaningful_node_hashes[:24], *meaningful_node_hashes[-16:]]))
    else:
        kept_nodes = tuple(meaningful_node_hashes)

    bundle_fp = hashlib.sha256("\n".join(canonical_bundle_parts).encode("utf-8")).hexdigest()
    header = f"【合并转发({len(collected)}条)】"
    if len(display_lines) > 24:
        omitted = len(display_lines) - 24
        selected_lines = [*display_lines[:16], f"...（中间省略 {omitted} 条）...", *display_lines[-8:]]
    else:
        selected_lines = display_lines
    body_joined = " / ".join(selected_lines) if selected_lines else f"含 {len(all_imgs)} 张图片"
    if len(body_joined) > 560:
        summary_text = (header + body_joined[:340] + " ... " + body_joined[-210:])[:600]
    else:
        summary_text = (header + body_joined)[:600]
    analysis_lines = "\n".join(selected_lines) if selected_lines else body_joined
    if len(analysis_lines) > 1340:
        analysis_text = (f"{header}\n{analysis_lines[:820]}\n...\n{analysis_lines[-490:]}")[:1400]
    else:
        analysis_text = (f"{header}\n{analysis_lines}")[:1400]
    return ForwardDigest(
        fingerprint=bundle_fp,
        node_hashes=kept_nodes,
        summary_text=summary_text,
        analysis_text=analysis_text,
        urls=tuple(all_urls),
        image_hashes=tuple(all_imgs),
        node_count=len(collected),
    )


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
        elif kind in {"image", "forward"}:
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


_UI_CHROME_PAREN_RE = re.compile(
    r"[（(][^（）()]{0,120}(?:状态栏|电量|信号|VPN|应用图标|个性签名|粉丝\d|关注\d|头像|关注按钮|\+关注|蓝标认证|黄色认证|三点菜单|齿轮图标)[^（）()]{0,120}[）)]"
)
_ANNOUNCEMENT_KEYWORD_RE = re.compile(
    r"(?:"
    r"动画化|動畫化|アニメ化|制作决定|製作決定|制作決定|放送决定|放送決定|上映决定|上映決定|"
    r"剧场版|劇場版|第二季|第三季|第四季|第\d+季|[2-9]期|续篇|續篇|続編|续作|續作|"
    r"定档|定檔|官宣|公开|公開|解禁|发表|発表|发售|発売|开播|開播|放送開始|放送开始|"
    r"预告|預告|先导|先導|特报|特報|声优|聲優|キャスト|スタッフ|视觉图|視覺圖|ティザー|"
    r"联动|聯動|コラボ|重制|重製|リメイク|新作|企划|企劃|プロジェクト|完结|完結|"
    r"连载再开|連載再開|休刊|停更|跳票|延期|获奖|獲獎|新情报|新情報|速报|速報|"
    r"\b(?:pv|cm|ova|oad|trailer|teaser|announced|announcement|adaptation|remake|season\s*\d+)\b"
    r")",
    re.I,
)
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_TAG_PREFIX_STRIP_RE = re.compile(r"(?:配文[：:]|图内容[：:]|\[[^\[\]\n]{1,12}\]\s*)")


def has_announcement_keyword(text: str, extra_keywords: Iterable[str] = ()) -> bool:
    """检测正文或图转文中是否包含中/日/英资讯公告强关键词（先剥离 URL 防误命中）。"""
    raw = _URL_RE.sub(" ", str(text or "")).strip()
    if not raw:
        return False
    if _ANNOUNCEMENT_KEYWORD_RE.search(raw):
        return True
    low = raw.lower()
    for kw in extra_keywords:
        cleaned = str(kw or "").strip().lower()
        if cleaned and cleaned in low:
            return True
    return False


def detect_script_profile(text: str) -> str:
    """轻量识别消息主体语种轮廓（zh / ja / en / ko / other），用于跨语种向量门槛放宽。"""
    cleaned = _TAG_PREFIX_STRIP_RE.sub(" ", _URL_RE.sub(" ", strip_at_mentions(str(text or ""))))
    kana = len(_KANA_RE.findall(cleaned))
    han = len(_HAN_RE.findall(cleaned))
    latin = len(_LATIN_RE.findall(cleaned))
    hangul = len(_HANGUL_RE.findall(cleaned))
    if kana >= 3 and kana / max(1, kana + han) >= 0.20:
        return "ja"
    if hangul >= 3:
        return "ko"
    if latin >= 12 and latin >= han * 2:
        return "en"
    if han >= 4:
        return "zh"
    return "other"


def is_cross_language_pair(text_a: str, text_b: str) -> bool:
    """判断两段内容是否属于可跨语种比对的不同语言（如日文原版 ↔ 中文搬运、英文官推 ↔ 中文快讯）。"""
    pa = detect_script_profile(text_a)
    pb = detect_script_profile(text_b)
    return pa != pb and pa in {"zh", "ja", "en", "ko"} and pb in {"zh", "ja", "en", "ko"}
_UI_CHROME_FOOTER_LINE_RE = re.compile(
    r"^(?:图中二维码与链接仅作画面内容呈现|待确认[：:]|底部为系统导航|整体为纯文字|配图部分[：:]|底部显示转发\d).*$"
)
_UI_CHROME_SENTENCE_RE = re.compile(
    r"(?:状态栏|电量\s*\d+%|VPN|信号|下载\s*App|App内打开|左上角关闭|右上角[^。；\n]{0,16}菜单|三点菜单|齿轮图标|显示原文|显示翻译|翻译自|系统导航横条|整体为纯文字动态|斜向水印|关注按钮|粉色\s*bilibili\s*logo|返回[”\"」]|私信[”\"」]按钮)"
)
_CORE_CONTENT_HINT_RE = re.compile(
    r"(?:正文|内容为|写道|宣布|表示|介绍|预告|公告|采访|定档|发布|搜集提问|嘉宾|官宣|作品|动画|消息|称[：:「“\"])"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")


def strip_ui_chrome_for_embedding(text: str) -> str:
    """轻量剥离 VLM 图转文中的手机状态栏/平台按钮/水印等 UI 壳子废话，保留正文事实。

    保守原则：只移除明显无正文的纯界面句与括号 UI 注释；若过滤后过短则回退原描述。
    """
    raw = str(text or "").strip()
    if len(raw) < 40:
        return raw

    cleaned_paragraphs: list[str] = []
    for para in raw.splitlines():
        line = para.strip()
        if not line or _UI_CHROME_FOOTER_LINE_RE.match(line):
            continue
        line = _UI_CHROME_PAREN_RE.sub("", line)
        kept_sentences: list[str] = []
        for sent in _SENTENCE_SPLIT_RE.split(line):
            s = sent.strip()
            if not s:
                continue
            if _UI_CHROME_SENTENCE_RE.search(s) and not _CORE_CONTENT_HINT_RE.search(s):
                continue
            kept_sentences.append(s)
        merged = _WHITESPACE_RE.sub(" ", "".join(kept_sentences)).strip(" ；;，,")
        if merged:
            cleaned_paragraphs.append(merged)

    result = "\n".join(cleaned_paragraphs).strip()
    return result if len(result) >= 20 else raw


def build_semantic_index_text(
    plain_text: str,
    image_digests: Sequence[Any],
    skip_categories: Iterable[str] = (),
    *,
    min_text_length: int = 12,
    min_image_description_length: int = 15,
    max_chars: int = 1200,
    extra_announcement_keywords: Iterable[str] = (),
) -> str:
    """组装供 Embedding 粗召回使用的语义文本（同时兼容标准 MaiBot 图转文与带【分类】标签的图转文）。

    规则：
    - 若正文或图转文命中中/日/英资讯公告关键词（如 动画化 / アニメ化 / 制作决定 / 定档 等），
      则连带放行配图（含海报/插图）一起入向量索引，并将短公告纯文本门槛放宽至 6 字；
    - 普通非公告消息中，命中 `skip_categories`（如 插图/COS/壁纸/梗图/照片/动画）的图片跳过向量索引；
    - 其余描述轻量剥离截图 UI 壳子后保留最长 800 字正文入向量索引。
    """
    excluded_cats = {str(c or "").strip().lower() for c in skip_categories if str(c or "").strip()}
    extra_kw = tuple(str(k).strip() for k in extra_announcement_keywords if str(k).strip())
    cleaned_text = strip_at_mentions(plain_text)
    if is_filler_text(cleaned_text):
        cleaned_text = ""

    valid_images: list[tuple[str, str]] = []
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
        if len(desc) >= min_image_description_length:
            valid_images.append((cat, desc))

    announcement_hit = has_announcement_keyword(cleaned_text, extra_kw) or any(
        has_announcement_keyword(desc, extra_kw) for _, desc in valid_images
    )

    img_parts: list[str] = []
    for cat, desc in valid_images:
        if not announcement_hit and cat and cat.lower() in excluded_cats:
            continue
        core_desc = strip_ui_chrome_for_embedding(desc)
        prefix = f"[{cat}] " if cat else ""
        img_parts.append(f"{prefix}{core_desc[:800]}")

    if img_parts:
        pieces = []
        if cleaned_text:
            pieces.append(f"配文：{cleaned_text[:280]}")
        pieces.append("图内容：" + "；".join(img_parts[:2]))
        return " | ".join(pieces)[:max_chars]

    # 纯文本：去掉裸 URL 后仍需满足长度门槛；命中公告关键词时放宽至 6 字（避免漏掉短官宣）
    text_no_url = _WHITESPACE_RE.sub(" ", _URL_RE.sub("", cleaned_text)).strip()
    effective_min_len = min(min_text_length, 6) if announcement_hit else min_text_length
    if len(text_no_url) < effective_min_len:
        return ""
    return cleaned_text[:max_chars]


def build_display_summary(
    plain_text: str,
    image_digests: Sequence[Any],
    urls: Sequence[str],
    *,
    max_chars: int = 600,
) -> str:
    """构造供 Decision 与人设吐槽使用的紧凑内容摘要（剥离截图 UI 壳子，保留正文要点）。"""
    cleaned_text = strip_at_mentions(plain_text)
    parts: list[str] = []
    if cleaned_text and not is_filler_text(cleaned_text):
        parts.append(cleaned_text[:200])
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
            core_desc = strip_ui_chrome_for_embedding(desc)
            prefix = f"[{cat}]" if cat else ""
            parts.append(f"{prefix}{core_desc[:480]}")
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
    if 170 <= days <= 195:
        return "约半年前"
    if days < 7 and rem_hours >= 3:
        return f"{days} 天 {rem_hours} 小时前"
    return f"{days} 天前"
