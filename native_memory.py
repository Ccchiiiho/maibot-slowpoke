"""公开事件提问的本地初筛、24 小时短期保护筛选、重复核查缓存与旁路证据校验。"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
import hashlib
import re
import time
import unicodedata
from urllib.parse import urlsplit

from .features import dot_normalized, has_announcement_keyword, is_filler_text, strip_at_mentions, unpack_vector


_CONSULTATION = re.compile(r"什么时候|几点|哪天|在哪里|在哪看|求资源|怎么又|有没有人|谁知道")
_GENERIC_EVENT_CUE = re.compile(
    r"辞职|复职|下台|上任|收购|合并|裁员|破产|停产|停服|关服|禁售|解禁|涨价|降价|发售|开卖|首发|"
    r"发布|公开|公布|宣布|官宣|上线|开播|播出|停播|复播|上映|定档|完结|延期|跳票|取消|获奖|翻车|辟谣|泄露|"
    r"公测|内测|改名|合作|联动|通过|生效|立案|判刑|起诉|事故|地震|台风|退市|上市|复出|结婚|离婚|去世",
    re.I,
)
_VAGUE_PREFIX = re.compile(r"^(?:[啊诶咦哦卧槽我靠我去草艹哈，,！!？?\s])*(?:这|那|它)(?:个|部|番|片|玩意儿?|东西|人|事|家)?")
_EVENT_MARKER_RE = re.compile(
    r"动画化|動畫化|アニメ化|制作决定|定档|开播|上映|预告|完结|延期|跳票|剧场版|续作|重制|联动|停更|休刊|"
    r"辞职|复职|下台|上任|裁员|收购|合并|破产|停产|停服|关服|禁售|解禁|复出|去世|结婚|离婚|上市|退市|"
    r"涨价|降价|公测|内测|发售|开卖|取消|辟谣|立案|起诉|判刑|翻车|获奖|爆料|"
    r"第?[一二三四五六七八九十0-9]+[季期部]|"
    r"(?<![a-z0-9])(?:pv|cm|ova|oad|trailer|teaser|remake|dlc|ipo|ceo|season\s*\d+)(?![a-z0-9])",
    re.I,
)
_NEWS_SHARE_CUE_RE = re.compile(
    r"(?:官方(?:已经|正式)?(?:宣布|公布|发布|官宣|确认|公开)|正式(?:宣布|公布|发布|官宣|定档|公开)|"
    r"制作决定|製作決定|定档|定檔|放送决定|放送決定|上映决定|将于\d|预计\d|公开最新|发布最新|"
    r"媒体报道|据报道|据悉|【(?:STAFF|CAST|资讯|速报|公告|新闻)】)",
    re.I,
)
# 仅保留三类固定后知后觉触发句式：明确迟知 / 后知后觉 / 惊讶确认（不按事件词或“已经/出了/官宣了”触发）
_LATE_REALIZATION_RE = re.compile(r"才(?:知道|发现|看到|听说|听到|得知)|(?<!刚)刚(?:知道|发现|得知)")
_HINDSIGHT_RE = re.compile(r"原来(?!的|如此|是这样|以为)|后知后觉|我(?:是不是)?(?:太)?火星")
_SURPRISE_CONFIRM_RE = re.compile(
    r"(?:居然|竟然).{0,60}(?:[?？]|(?:了|过)[!！]|了吗|了么|了啊|了呀|了哇|了呢|啊$|呀$|吗$|么$)"
)
_EXPLICIT_LATE_PREFIX_RE = re.compile(
    r"^(?:[啊诶咦哦卧槽我靠我去草艹哈，,！!？?\s])*(?:"
    r"我?(?:才(?:知道|发现|看到|听说|听到|得知)|(?<!刚)刚(?:知道|发现|得知))"
    r"|原来(?!的|如此|是这样|以为)|后知后觉|我(?:是不是)?(?:太)?火星"
    r")"
)
_FAST_STOP_TOKENS = frozenset(
    {
        "消息",
        "新闻",
        "事情",
        "东西",
        "这个",
        "那个",
        "大家",
        "群里",
        "今天",
        "刚才",
        "最近",
        "官方",
        "正式",
        "公开",
        "发布",
        "宣布",
        "公布",
        "居然",
        "竟然",
        "原来",
        "已经",
        "真的",
    }
)
_QUESTION_SPLIT_RE = re.compile(
    r"(?:我?才(?:知道|发现|看到|听说|听到|得知)|我?刚(?:知道|发现|得知)|后知后觉|我(?:是不是)?(?:太)?火星|"
    r"居然都|居然|竟然|原来|已经|早就|真的|不是吧|卧槽|好家伙|出来|发布|公开|了吗|了啊|了呀|了呢|了么|"
    r"[了啊呀吗么呢吧新出有要被在的也又还就都？?!！，,。.\s]+)"
)
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]{2,}")


def discussion_only(text: str) -> bool:
    """普通追问和口语感叹不走搬运查重。"""
    return bool(re.search(
        r"(?:[?？]|的吗|的么|是吗|了吗|了么|是吧|了吧|了啊|了呀|了哇|了诶|好家伙|震惊|卧槽)[!！。…]*$", text))


def is_vague_reference(text: str) -> bool:
    cleaned = strip_at_mentions(text)
    if not cleaned:
        return True
    if not _VAGUE_PREFIX.match(cleaned):
        return False
    # 去掉前缀代词后如果没有独立实体名（长度过短），视为依赖上文的模糊指代
    rest = _VAGUE_PREFIX.sub("", cleaned).strip()
    return len(rest) <= 14


def event_conflict_tokens(text: str) -> frozenset[str]:
    """提取事件阶段/动作核心词，防止缓存把同一主体的不同事件或新进展误拦。"""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    found: set[str] = set()
    for match in _EVENT_MARKER_RE.finditer(normalized):
        tok = re.sub(r"\s+", "", match.group(0))
        if tok in {"動畫化", "アニメ化"}:
            tok = "动画化"
        elif tok in {"预告", "trailer", "teaser"}:
            tok = "pv"
        found.add(tok)
    return frozenset(found)


def _extract_fast_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    tokens: list[str] = []
    for chunk in _QUESTION_SPLIT_RE.split(norm):
        part = chunk.strip()
        if not part:
            continue
        for tok in _ALNUM_TOKEN_RE.findall(part):
            if tok not in _FAST_STOP_TOKENS:
                tokens.append(tok)
        for tok in _CJK_RUN_RE.findall(part):
            if tok not in _FAST_STOP_TOKENS:
                tokens.append(tok)
    return list(dict.fromkeys(tokens))


def looks_like_news_share(text: str) -> bool:
    """判断纯文本是否属于资讯/官宣搬运正文（即便夹带“已经”“居然是真的！”等感叹词也应走搬运检测）。"""
    cleaned = strip_at_mentions(text)
    if not cleaned or len(cleaned) < 16:
        return False
    # 明确以迟知/后知后觉句式起头时，优先交给公开核查路径，不被资讯特征反抢
    if _EXPLICIT_LATE_PREFIX_RE.match(cleaned):
        return False
    # 明确以问号或疑问尾词收尾的短提问不属于纯搬运陈述
    if re.search(r"[?？]\s*$|吗[!！。…]*$|么[!！。…]*$", cleaned):
        return False
    has_title = bool(re.search(r"[《「『][^》」』\n]{2,64}[》」』]", cleaned))
    has_date = bool(re.search(r"(?:20\d{2}\s*年|\d{1,2}\s*月|明年|今年|今秋|明春|冬季|夏季|秋季|春季|\d{4}[-/]\d{1,2})", cleaned))
    has_formal_cue = bool(_NEWS_SHARE_CUE_RE.search(cleaned))
    if has_formal_cue and (has_title or has_date or len(cleaned) >= 22):
        return True
    return len(cleaned) >= 26 and has_title and (has_announcement_keyword(cleaned) or _GENERIC_EVENT_CUE.search(cleaned))


def follows_announcement(text: str, recent: list[str], *, allow_implicit: bool = True) -> bool:
    return find_followed_announcement_index(text, recent, allow_implicit=allow_implicit) is not None


def find_followed_announcement_index(text: str, recent: list[str], *, allow_implicit: bool = True) -> int | None:
    """零模型快速跟问路径：返回命中的 recent 下标（供计算剩余 24h 保护 TTL），未命中返回 None。"""
    def compact(value: str) -> str:
        return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value).casefold())

    question = re.sub(
        r"我?才(?:知道|发现|看到|听说|听到|得知)|我?刚(?:知道|发现|得知)|后知后觉|我(?:是不是)?(?:太)?火星|"
        r"居然|竟然|原来|已经|早就|都(?=出|有)|出(?=第)",
        "",
        compact(text),
    )
    question = re.sub(r"(?:出来|发布|公开|出)?[了啊呀吗么呢吧]+$", "", question)
    fast_tokens = _extract_fast_tokens(text)
    for idx in range(len(recent) - 1, -1, -1):
        line = recent[idx]
        if line.rstrip().endswith(("?", "？")):
            continue
        news = compact(line)
        if len(question) >= 4 and question in news:
            return idx
        if (
            len(fast_tokens) >= 2
            and sum(len(t) for t in fast_tokens) >= 4
            and all(tok in news for tok in fast_tokens)
        ):
            return idx
        if allow_implicit and idx == len(recent) - 1 and (has_announcement_keyword(line) or _GENERIC_EVENT_CUE.search(line)):
            if re.fullmatch(r"[啊诶咦哦]?[这那它][也都]?[有出]?", question):
                return idx
    return None


def fingerprint(text: str) -> str:
    """规范化文本指纹（用于去重与缓存精确命中）。"""
    canonical = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
    return hashlib.sha256(canonical.encode()).hexdigest()


def possible_question(text: str) -> bool:
    """仅保留三类固定后知后觉触发句式（明确迟知 / 后知后觉 / 惊讶确认），语义交给 Decision 判断。"""
    if not 4 <= len(text) <= 180 or _CONSULTATION.search(text):
        return False
    if looks_like_news_share(text):
        return False
    return bool(
        _LATE_REALIZATION_RE.search(text)
        or _HINDSIGHT_RE.search(text)
        or _SURPRISE_CONFIRM_RE.search(text)
    )


def search_terms(text: str) -> str:
    """静默旁路只传公开事件关键词，不带群聊上下文、链接或账号。"""
    if "[隐去]" in text or re.search(r"@|＠|\d{5,}|我[们家群司]|你[们家群司]|本群|私聊", text):
        return ""
    words = re.sub(r"我才知道|居然|原来|竟然|才知道|才发现|才听说|已经|早就|都(?=出|有|要|已)|[啊呀呢吗了]+(?=[?？!！]*$)", " ", text)
    query = " ".join(re.findall(r"[\w一-龥]+", words)).strip()
    if len(query) < 3 or query.startswith(("这", "那", "他", "她", "它")):
        return ""
    return query[:100] + " 公开消息 日期"


def dated_sources(payload: dict, today: date, min_days: int) -> list[dict]:
    """只接受搜索服务实际给出的早期日期、网页和摘录，拒绝模型补写日期。"""
    sources = []
    for hit in (payload.get("results") or [])[:5]:
        if not isinstance(hit, dict):
            continue
        url = str(hit.get("url") or "").strip()
        try:
            published = date.fromisoformat(str(hit.get("published_at") or "")[:10])
            parsed = urlsplit(url)
        except ValueError:
            continue
        snippet = str(hit.get("snippet") or "").strip()[:480]
        if ((today - published).days < min_days or not snippet or not parsed.hostname
                or parsed.scheme not in {"https", "http"} or parsed.username or re.search(r"\s", url)):
            continue
        sources.append(dict(title=str(hit.get("title") or "")[:160], snippet=snippet,
                            url=url, published=published.isoformat()))
    return sources


def supported_reply(choice: dict, sources: list[dict], today: date) -> str:
    """按已核对报道与提问的时间差估算月数，不推断首次官宣日期。"""
    index = choice.get("source")
    quote = choice.get("quote")
    if choice.get("verified") is not True or type(index) is not int or not 1 <= index <= len(sources):
        return ""
    hit = sources[index-1]
    if not isinstance(quote, str) or not 8 <= len(quote.strip()) <= 180 or quote not in hit["snippet"]:
        return ""
    days = (today - date.fromisoformat(hit["published"])).days
    if days >= 30:
        age = f"大概 {round(days * 12 / 365.25)} 个月前"
    elif days >= 7:
        age = f"{days // 7} 周前"
    else:
        age = f"{days} 天前"
    return f"这事{age}就有消息啦。{hit['url']}"


VERDICT_TTLS: dict[str, float] = {
    "recent_followup": 6 * 3600.0,
    "verification_submitted": 180.0,
    "verified_old_news": 2 * 3600.0,
    "no_public_evidence": 3600.0,
}


@dataclass
class CachedVerdict:
    verdict: str
    fp: str
    event_tokens: frozenset[str]
    embedding: bytes | None
    embedding_dim: int
    expires_at: float


class EventVerdictCache:
    """按群隔离、有容量上限的短期事件判定缓存（指纹精确命中 + 高阈值向量复用 + 事件词防冲突）。"""

    def __init__(
        self,
        *,
        max_sessions: int = 256,
        max_per_session: int = 64,
        vector_threshold: float = 0.86,
    ) -> None:
        self._max_sessions = max(1, int(max_sessions))
        self._max_per_session = max(1, int(max_per_session))
        self._vector_threshold = float(vector_threshold)
        self._sessions: OrderedDict[str, OrderedDict[str, CachedVerdict]] = OrderedDict()

    def _evict_expired(self, bucket: OrderedDict[str, CachedVerdict], now: float) -> None:
        expired = [k for k, entry in bucket.items() if entry.expires_at <= now]
        for k in expired:
            bucket.pop(k, None)

    def lookup_exact(self, sid: str, text: str, *, now: float | None = None) -> str | None:
        if not sid or not text or is_vague_reference(text):
            return None
        bucket = self._sessions.get(sid)
        if not bucket:
            return None
        current = time.monotonic() if now is None else now
        self._evict_expired(bucket, current)
        fp = fingerprint(text)
        entry = bucket.get(fp)
        if entry is None:
            return None
        bucket.move_to_end(fp)
        self._sessions.move_to_end(sid)
        return entry.verdict

    def lookup_semantic(
        self,
        sid: str,
        text: str,
        embedding_blob: bytes | None,
        embedding_dim: int,
        *,
        now: float | None = None,
    ) -> str | None:
        if not sid or not embedding_blob or embedding_dim <= 0 or is_vague_reference(text):
            return None
        bucket = self._sessions.get(sid)
        if not bucket:
            return None
        current = time.monotonic() if now is None else now
        self._evict_expired(bucket, current)
        if not bucket:
            return None
        q_arr = unpack_vector(embedding_blob)
        q_tokens = event_conflict_tokens(text)
        best_fp = ""
        best_sim = self._vector_threshold - 1e-9
        best_verdict: str | None = None
        for fp, entry in bucket.items():
            if not entry.embedding or entry.embedding_dim != embedding_dim:
                continue
            # 防止同一主体的不同事件或新进展（如“制作决定”与“新PV”、“辞职”与“复职”）被旧缓存误拦：
            # 若双方提取出的事件词不一致，或缺少事件词时相似度不足极高门槛，不复用语义缓存。
            if q_tokens != entry.event_tokens:
                continue
            min_sim = self._vector_threshold if q_tokens else max(self._vector_threshold, 0.94)
            sim = dot_normalized(q_arr, unpack_vector(entry.embedding))
            if sim >= min_sim and sim > best_sim:
                best_sim = sim
                best_fp = fp
                best_verdict = entry.verdict
        if best_verdict is not None and best_fp:
            bucket.move_to_end(best_fp)
            self._sessions.move_to_end(sid)
        return best_verdict

    def put(
        self,
        sid: str,
        verdict: str,
        text: str,
        embedding_blob: bytes | None = None,
        embedding_dim: int = 0,
        *,
        ttl_seconds: float | None = None,
        now: float | None = None,
    ) -> bool:
        if not sid or not text or verdict not in VERDICT_TTLS or is_vague_reference(text):
            return False
        ttl = VERDICT_TTLS[verdict] if ttl_seconds is None else max(1.0, float(ttl_seconds))
        current = time.monotonic() if now is None else now
        bucket = self._sessions.get(sid)
        if bucket is None:
            bucket = OrderedDict()
            self._sessions[sid] = bucket
        self._evict_expired(bucket, current)
        fp = fingerprint(text)
        bucket[fp] = CachedVerdict(
            verdict=verdict,
            fp=fp,
            event_tokens=event_conflict_tokens(text),
            embedding=embedding_blob if (embedding_blob and embedding_dim > 0) else None,
            embedding_dim=embedding_dim if (embedding_blob and embedding_dim > 0) else 0,
            expires_at=current + ttl,
        )
        bucket.move_to_end(fp)
        while len(bucket) > self._max_per_session:
            bucket.popitem(last=False)
        self._sessions.move_to_end(sid)
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return True

    def clear_session(self, sid: str) -> None:
        self._sessions.pop(sid, None)

    def clear(self) -> None:
        self._sessions.clear()
