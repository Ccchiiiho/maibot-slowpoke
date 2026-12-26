"""MaiBot 1.5 原生群聊火星救援插件（chiho.slowpoke）。

完全基于 MaiBot 1.5 官方插件 SDK 构建，不依赖任何第三方自研插件 API：
- L0 硬特征（0 模型开销）：`chat.receive.after_process` 纯观察模式零阻塞入站，同群规范化 URL/BV/推文 ID、
  同群图片 SHA-256、64 位 dHash 感知哈希（优先官方 `image.get_by_hash`）；
- L1 图转文复用 + 短等待懒补录 + 向量粗召回：复用 MaiBot 宿主 `Images` 表原生 VLM 描述（绝不重复调 VLM），
  超短等待窗后在 `maisaka.planner.before_request` / 后续消息零轮询懒补录，调用原生 `ctx.llm.embed`
  写入按 `session_id` 严格隔离的本地 SQLite；
- L2 Decision 精判：对疑似候选调用 Gemini Decision 2 / Jev / MAI Decision 1 做 5 分类校准打分，
  区分「真火星」与「同事件新进展 / 日常同主题讨论 / 主动玩梗」；
- L3 人设吐槽 + Planner 防撞车：通过 `ctx.personality.get_current()` 实时读取机器人当前人设，调用独立可配置轻量模型
  （默认 `fast_model` 或指定轻量模型名）生成 1~2 句人设吐槽，并在主 Planner 尾部注入一次性防重复提示。
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import contextlib
import copy
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Optional, Sequence, Tuple

from maibot_sdk import (
    API,
    Command,
    HookHandler,
    MaiBotPlugin,
)
try:
    from maibot_sdk import CONFIG_RELOAD_SCOPE_SELF
except ImportError:
    CONFIG_RELOAD_SCOPE_SELF = "self"
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder

from .config import MarsDetectorConfig
from .decision_client import MarsDecisionClient
from .features import (
    build_display_summary,
    build_semantic_index_text,
    extract_normalized_urls,
    extract_sender_plain_text,
    format_elapsed_zh,
    has_image_segments,
    is_emoji_only_message,
    is_mars_command,
    looks_like_command,
    pack_vector,
    strip_ui_chrome_for_embedding,
)
from .image_reader import (
    ImageDigest,
    NativeImageReader,
    is_vlm_row_processed,
    looks_like_refusal,
    parse_category_and_body,
)
from .roaster import MarsFactCard, MarsRoaster
from .store import MarsEntry, MarsStore

_MAX_PROCESSED_CACHE = 2048
_MAX_EVENT_DEDUP_CACHE = 1024
_MAX_BG_TASKS = 128
_MAX_PENDING_SESSIONS = 256
_MAX_SKIPPED_BACKFILL_IDS = 1024
_MAX_RECENT_ROASTS = 256
_BACKFILL_THROTTLE_SECONDS = 15.0
_BACKFILL_LOOKBACK_SECONDS = 7200.0
_BACKFILL_BATCH_LIMIT = 6
_RECENT_ROAST_TTL_SECONDS = 90.0
_PLANNER_NOTE_ITEM_ID = "slowpoke:recent_roast_notice"
_MAIN_PLANNER_TOOL_NAMES = frozenset({"wait", "reply", "tool_search"})
_PRUNE_INTERVAL = 20


def _is_main_planner_request(tool_definitions: Any) -> bool:
    """区分主 Planner 与子代理请求（仅主 Planner 拥有 wait / reply / tool_search）。"""
    if not isinstance(tool_definitions, list) or not tool_definitions:
        return True
    for item in tool_definitions:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        name = str((fn.get("name") if isinstance(fn, dict) else item.get("name")) or "").strip()
        if name in _MAIN_PLANNER_TOOL_NAMES:
            return True
    return False


@dataclass(frozen=True)
class _Candidate:
    entry: MarsEntry
    match_kind: str
    score_desc: str
    deterministic: bool = False


def _unwrap_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("result"), dict):
        return raw["result"]
    return raw


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    text = str(value or "").strip()
    if text:
        try:
            ts = float(text)
            if ts > 0:
                return ts
        except ValueError:
            pass
    return time.time()


def _extract_group_id(message: dict[str, Any]) -> str:
    gid = str(message.get("group_id") or "").strip()
    if gid:
        return gid
    info = message.get("message_info")
    if isinstance(info, dict):
        group_info = info.get("group_info")
        if isinstance(group_info, dict):
            return str(group_info.get("group_id") or "").strip()
    return ""


def _extract_session_id(message: dict[str, Any]) -> str:
    for key in ("session_id", "stream_id", "chat_id"):
        val = str(message.get(key) or "").strip()
        if val:
            return val
    return ""


def _extract_message_id(message: dict[str, Any]) -> str:
    for key in ("message_id", "id"):
        val = str(message.get(key) or "").strip()
        if val:
            return val
    info = message.get("message_info")
    if isinstance(info, dict):
        return str(info.get("message_id") or "").strip()
    return ""


def _extract_sender(message: dict[str, Any]) -> tuple[str, str]:
    sender_id = str(message.get("sender_id") or message.get("user_id") or "").strip()
    sender_name = str(
        message.get("sender_name") or message.get("user_cardname") or message.get("user_nickname") or ""
    ).strip()
    info = message.get("message_info")
    if isinstance(info, dict):
        uinfo = info.get("user_info")
        if isinstance(uinfo, dict):
            if not sender_id:
                sender_id = str(uinfo.get("user_id") or "").strip()
            if not sender_name:
                sender_name = str(uinfo.get("user_cardname") or uinfo.get("user_nickname") or "").strip()
    return sender_id, sender_name or "群友"


def _is_system_notice(message: dict[str, Any], message_id: str, plain_text: str) -> bool:
    if bool(message.get("is_notify")):
        return True
    mid = str(message_id or "").strip().lower()
    if mid.startswith(("qq-notice-", "notice-", "system-")):
        return True
    if str(plain_text or "").strip().startswith("[事件-"):
        return True
    return False


def _collect_urls_with_images(plain_text: str, image_digests: list[ImageDigest]) -> list[str]:
    """合并正文与图转文中的归一化 URL / BV 号（去重保序）。"""
    found: list[str] = []
    seen: set[str] = set()
    for key in extract_normalized_urls(plain_text):
        if key not in seen:
            seen.add(key)
            found.append(key)
    for item in image_digests:
        desc = item.body_description or item.description
        if not desc:
            continue
        for key in extract_normalized_urls(desc):
            if key not in seen:
                seen.add(key)
                found.append(key)
    return found


class MarsDetectorPlugin(MaiBotPlugin):
    """MaiBot 1.5 原生群聊火星救援插件（chiho.slowpoke）。"""

    config_model = MarsDetectorConfig

    def __init__(self) -> None:
        super().__init__()
        self._fallback_cfg = MarsDetectorConfig()
        self._store: Optional[MarsStore] = None
        self._image_reader: Optional[NativeImageReader] = None
        self._decision_client: Optional[MarsDecisionClient] = None
        self._roaster = MarsRoaster()
        self._qq_account: str = ""
        self._bg_tasks: set[asyncio.Task[bool]] = set()
        self._worker_sem = asyncio.Semaphore(4)
        self._image_wait_sem = asyncio.Semaphore(16)
        self._processed_messages: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._group_last_roast: dict[str, float] = {}
        self._event_last_roast: OrderedDict[tuple[str, int], float] = OrderedDict()
        self._session_insert_counts: dict[str, int] = {}
        self._sessions_with_pending_images: OrderedDict[str, float] = OrderedDict()
        self._backfill_running: set[str] = set()
        self._backfill_last_run: dict[str, float] = {}
        self._backfill_skipped_entry_ids: OrderedDict[int, float] = OrderedDict()
        self._recent_roasts: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._stats: dict[str, int] = {
            "indexed": 0,
            "lazy_backfilled": 0,
            "l0_url_hits": 0,
            "l0_hash_hits": 0,
            "l0_phash_hits": 0,
            "l1_vector_recalls": 0,
            "l2_decision_calls": 0,
            "l2_decision_mars": 0,
            "l2_decision_rejected": 0,
            "roasts_sent": 0,
            "observed_only": 0,
            "skipped_cooldown": 0,
            "skipped_quiet": 0,
        }

    @property
    def cfg(self) -> MarsDetectorConfig:
        try:
            loaded = self.config
            if isinstance(loaded, MarsDetectorConfig):
                return loaded
        except (RuntimeError, AttributeError):
            pass
        return self._fallback_cfg

    def _data_dir(self) -> Path:
        try:
            return Path(self.ctx.paths.data_dir)
        except Exception:
            return Path("data") / "plugins" / "chiho.slowpoke"

    def _ensure_store(self) -> MarsStore:
        if self._store is None:
            self._store = MarsStore(self._data_dir() / "slowpoke.sqlite3")
        return self._store

    def _ensure_image_reader(self) -> NativeImageReader:
        if self._image_reader is None:
            hints: list[Path | None] = []
            paths = getattr(getattr(self, "ctx", None), "paths", None)
            if paths is not None:
                runtime_dir = getattr(paths, "runtime_dir", None)
                data_dir = getattr(paths, "data_dir", None)
                if runtime_dir:
                    hints.append(Path(runtime_dir))
                if data_dir:
                    hints.append(Path(data_dir))
            hints.append(Path(__file__).resolve().parent)
            self._image_reader = NativeImageReader(root_hints=hints)
        return self._image_reader

    async def on_load(self) -> None:
        store = self._ensure_store()
        await asyncio.to_thread(store.preload_group_overrides)
        self._ensure_image_reader()
        await self._load_identity()
        await self._rebuild_decision_client()

    async def on_unload(self) -> None:
        tasks = list(self._bg_tasks)
        self._bg_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(Exception):
                await asyncio.gather(*tasks, return_exceptions=True)
        if self._image_reader is not None:
            with contextlib.suppress(Exception):
                await self._image_reader.close()
            self._image_reader = None
        await self._close_decision_client()
        if self._store is not None:
            self._store.close()
            self._store = None

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        del config_data, version
        if scope == "bot":
            self._roaster.invalidate_persona_cache()
            await self._load_identity()
            return
        if scope != CONFIG_RELOAD_SCOPE_SELF:
            return
        self._roaster.invalidate_persona_cache()
        if not self.cfg.plugin.enabled:
            await self._close_decision_client()
            return
        self._ensure_store()
        self._ensure_image_reader()
        await self._load_identity()
        await self._rebuild_decision_client()

    async def _load_identity(self) -> None:
        try:
            acc = await self.ctx.config.get("bot.qq_account", "")
            self._qq_account = str(acc or "").strip()
        except Exception:
            self._qq_account = ""

    async def _close_decision_client(self) -> None:
        client, self._decision_client = self._decision_client, None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.close()

    async def _rebuild_decision_client(self) -> None:
        await self._close_decision_client()
        dcfg = self.cfg.decision
        if not self.cfg.plugin.enabled or not dcfg.enabled:
            return
        try:
            client = MarsDecisionClient(
                provider=dcfg.provider,
                api_base=dcfg.api_base,
                api_key=dcfg.api_key,
                model=dcfg.model,
                proxy_url=dcfg.proxy_url,
                timeout_ms=dcfg.timeout_ms,
            )
        except Exception as exc:
            self._log_warning("火星 Decision 客户端初始化失败（%s）", type(exc).__name__)
            return
        if not client.is_ready:
            await client.close()
            self._log_warning(
                "火星 Decision 已开启但未检测到可用 API Key（provider=%s），向量与边缘图匹配将暂不触发吐槽",
                dcfg.provider,
            )
            return
        self._decision_client = client
        self._log_info(
            "火星 Decision 精判已就绪：%s / %s（min_confidence=%.2f）",
            client.provider,
            client.model,
            dcfg.min_confidence,
        )

    def _is_group_enabled(self, group_id: str) -> bool:
        gid = str(group_id or "").strip()
        if not gid:
            return False
        scope = self.cfg.scope
        blacklist = {str(x).strip() for x in scope.blacklist_groups if str(x).strip()}
        if gid in blacklist:
            return False

        store = self._ensure_store()
        override = store.get_group_override(gid)
        if override is not None:
            return override

        if scope.mode == "all":
            return True
        whitelist = {str(x).strip() for x in scope.whitelist_groups if str(x).strip()}
        return gid in whitelist

    def _is_self_message(self, message: dict[str, Any], sender_id: str) -> bool:
        if bool(message.get("is_self") or message.get("outgoing")):
            return True
        account = str(message.get("account_id") or self._qq_account or "").strip()
        return bool(account and sender_id and sender_id == account)

    def _mark_processed(self, session_id: str, message_id: str) -> bool:
        key = (session_id, message_id)
        if key in self._processed_messages:
            return False
        self._processed_messages[key] = time.monotonic()
        while len(self._processed_messages) > _MAX_PROCESSED_CACHE:
            self._processed_messages.popitem(last=False)
        return True

    # ------------------------------------------------------------------ 入站观察 Hook 与 Planner 协同 Hook

    @HookHandler(
        "chat.receive.after_process",
        mode=HookMode.OBSERVE,
        order=HookOrder.NORMAL,
        error_policy=ErrorPolicy.LOG,
    )
    async def on_receive_after_process(
        self,
        message: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if not self.cfg.plugin.enabled or not isinstance(message, dict):
            return {}
        if bool(message.get("is_command")):
            return {}
        group_id = _extract_group_id(message)
        if not group_id:
            return {}

        plain_text = extract_sender_plain_text(message)
        if is_mars_command(plain_text):
            return {}

        session_id = _extract_session_id(message)
        message_id = _extract_message_id(message)
        if not session_id or not message_id:
            return {}

        sender_id, _ = _extract_sender(message)
        if self._is_self_message(message, sender_id):
            return {}
        if _is_system_notice(message, message_id, plain_text):
            return {}
        if looks_like_command(plain_text) or is_emoji_only_message(message):
            return {}
        if not self._is_group_enabled(group_id):
            return {}
        if len(self._bg_tasks) >= _MAX_BG_TASKS:
            self._log_warning("火星检测后台队列已满（%d），跳过当前消息", len(self._bg_tasks))
            return {}
        if not self._mark_processed(session_id, message_id):
            return {}

        self._dispatch(copy.deepcopy(message))
        if session_id in self._sessions_with_pending_images:
            self._schedule_lazy_backfill(session_id)
        return {}

    @HookHandler(
        "maisaka.planner.before_request",
        name="mars_planner_sync",
        description="识图刷新后、Planner 请求前非阻塞触发待补全图片懒补录，并注入近期火星防重复提示。",
        mode=HookMode.BLOCKING,
        order=HookOrder.NORMAL,
        timeout_ms=1500,
        error_policy=ErrorPolicy.SKIP,
    )
    async def on_planner_before_request(
        self,
        items: list[dict[str, Any]] | None = None,
        session_id: str = "",
        tool_definitions: list[dict[str, Any]] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if not self.cfg.plugin.enabled:
            return {}
        sid = str(session_id or "").strip()
        if not sid:
            return {}

        # 1. 宿主刚完成本轮视觉刷新：顺手非阻塞唤醒待补全图片的懒补录，不阻塞 Planner
        if sid in self._sessions_with_pending_images:
            self._schedule_lazy_backfill(sid, force=True)

        # 2. 仅主 Planner 且近期刚发出火星吐槽时，在尾部追加一次性提示防麦麦二次重复吐槽（不改静态系统前缀）
        if not isinstance(items, list) or not _is_main_planner_request(tool_definitions):
            return {}

        recent = self._recent_roasts.get(sid)
        if recent is None:
            return {}
        roast_mono, note_summary = recent
        if time.monotonic() - roast_mono > _RECENT_ROAST_TTL_SECONDS:
            self._recent_roasts.pop(sid, None)
            return {}

        self._recent_roasts.pop(sid, None)
        cleaned_items = [
            it
            for it in items
            if not (
                isinstance(it, dict)
                and isinstance(it.get("meta"), dict)
                and it["meta"].get("item_id") == _PLANNER_NOTE_ITEM_ID
            )
        ]
        note_item = {
            "item_type": "UserMessageItem",
            "meta": {
                "item_id": _PLANNER_NOTE_ITEM_ID,
                "logical_turn_id": None,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            "parts": [
                {
                    "type": "text",
                    "text": (
                        f"[火星救援状态提示] 你刚刚已经引用回复并吐槽了群友的重发内容（{note_summary}），"
                        "本轮请勿再重复提醒火星或对同一条旧内容二次吐槽。"
                    ),
                }
            ],
        }
        cleaned_items.append(note_item)
        return {
            "action": "continue",
            "modified_kwargs": {
                **_kwargs,
                "items": cleaned_items,
                "session_id": sid,
                "tool_definitions": tool_definitions,
            },
        }

    def _dispatch(self, message: dict[str, Any]) -> asyncio.Task[bool]:
        task = asyncio.create_task(self._process_group_message_guarded(message), name="slowpoke")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def _process_group_message_guarded(self, message: dict[str, Any]) -> bool:
        try:
            result = await self.process_group_message(message)
            return result is not None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log_warning("火星检测后台处理异常（%s）", type(exc).__name__)
            return True

    # ------------------------------------------------------------------ 核心四层检测管道

    async def process_group_message(self, message: dict[str, Any], *, index_only: bool = False) -> Optional[dict[str, Any]]:
        """执行单条群聊消息的 L0 -> L1 -> L2 -> L3 火星检测与入库。"""
        if not self.cfg.plugin.enabled or bool(message.get("is_command")):
            return None
        group_id = _extract_group_id(message)
        session_id = _extract_session_id(message)
        message_id = _extract_message_id(message)
        if not group_id or not session_id or not message_id:
            return None
        if not self._is_group_enabled(group_id):
            return None

        sender_id, sender_name = _extract_sender(message)
        if self._is_self_message(message, sender_id):
            return None

        plain_text = extract_sender_plain_text(message)
        if _is_system_notice(message, message_id, plain_text):
            return None
        if looks_like_command(plain_text) or is_emoji_only_message(message):
            return None

        msg_ts = _parse_timestamp(message.get("timestamp"))
        dcfg = self.cfg.detection
        store = self._ensure_store()
        min_ts = msg_ts - float(dcfg.max_age_days) * 86400.0
        max_ts = msg_ts - float(dcfg.min_age_minutes) * 60.0
        same_sender_cutoff_ts = (
            msg_ts - float(dcfg.ignore_same_sender_hours) * 3600.0
            if dcfg.ignore_same_sender_hours > 0
            else 0.0
        )

        image_digests: list[ImageDigest] = []
        has_images = has_image_segments(message)
        deterministic_hit: Optional[_Candidate] = None
        review_candidates: list[_Candidate] = []
        need_image_wait = False
        prev_urls: set[str] = set()
        prev_hashes: set[str] = set()
        prev_phashes: set[str] = set()

        # 1 & 2. 0ms 快速读取原生图片特征并执行 L0 确定性查重（不阻塞于慢 VLM）
        async with self._worker_sem:
            if has_images:
                reader = self._ensure_image_reader()
                image_digests = await reader.read_message_digests(
                    self.ctx,
                    message,
                    wait_seconds=0.0,
                    include_phash=bool(dcfg.enable_phash_match),
                )

            image_hashes = [item.image_hash for item in image_digests if item.image_hash]
            image_phashes = [item.phash for item in image_digests if item.phash]
            image_categories = [item.category for item in image_digests if item.category]
            urls = _collect_urls_with_images(plain_text, image_digests) if dcfg.enable_url_match else []

            if max_ts >= min_ts:
                if urls and dcfg.enable_url_match:
                    hit = await asyncio.to_thread(
                        store.find_by_urls,
                        session_id,
                        urls,
                        min_ts=min_ts,
                        max_ts=max_ts,
                        exclude_message_id=message_id,
                        same_sender_id=sender_id,
                        same_sender_cutoff_ts=same_sender_cutoff_ts,
                    )
                    if hit is not None:
                        entry, matched_url = hit
                        self._stats["l0_url_hits"] += 1
                        deterministic_hit = _Candidate(
                            entry=entry,
                            match_kind="url",
                            score_desc=f"同一归一化链接({matched_url[:60]})",
                            deterministic=True,
                        )

                if deterministic_hit is None and image_hashes and dcfg.enable_exact_hash_match:
                    hit = await asyncio.to_thread(
                        store.find_by_image_hashes,
                        session_id,
                        image_hashes,
                        min_ts=min_ts,
                        max_ts=max_ts,
                        exclude_message_id=message_id,
                        same_sender_id=sender_id,
                        same_sender_cutoff_ts=same_sender_cutoff_ts,
                    )
                    if hit is not None:
                        entry, _ = hit
                        self._stats["l0_hash_hits"] += 1
                        deterministic_hit = _Candidate(
                            entry=entry,
                            match_kind="image_hash",
                            score_desc="同群完全相同原图(SHA-256一致)",
                            deterministic=True,
                        )

                if deterministic_hit is None and image_phashes and dcfg.enable_phash_match:
                    max_dist = max(int(dcfg.phash_strict_distance), int(dcfg.phash_review_distance))
                    hit = await asyncio.to_thread(
                        store.find_by_phash,
                        session_id,
                        image_phashes,
                        max_distance=max_dist,
                        min_ts=min_ts,
                        max_ts=max_ts,
                        exclude_message_id=message_id,
                        same_sender_id=sender_id,
                        same_sender_cutoff_ts=same_sender_cutoff_ts,
                    )
                    if hit is not None:
                        entry, dist = hit
                        if dist <= int(dcfg.phash_strict_distance):
                            self._stats["l0_phash_hits"] += 1
                            deterministic_hit = _Candidate(
                                entry=entry,
                                match_kind="phash_strict",
                                score_desc=f"同图高度视觉一致(dHash距离={dist}/64)",
                                deterministic=True,
                            )
                        elif dist <= int(dcfg.phash_review_distance):
                            review_candidates.append(
                                _Candidate(
                                    entry=entry,
                                    match_kind="phash_decision",
                                    score_desc=f"疑似相似旧图(dHash距离={dist}/64)",
                                    deterministic=False,
                                )
                            )

            need_image_wait = (
                deterministic_hit is None
                and has_images
                and bool(image_digests)
                and float(dcfg.image_wait_seconds) > 0
                and any(not item.description and not item.is_refused for item in image_digests)
            )
            if need_image_wait:
                prev_urls = set(urls)
                prev_hashes = set(image_hashes)
                prev_phashes = set(image_phashes)
                # 先将已拿到的哈希/dHash 写入索引，确保等待期间同图不会被漏掉
                early_summary = build_display_summary(plain_text, image_digests, urls)
                await asyncio.to_thread(
                    store.upsert_entry,
                    session_id=session_id,
                    message_id=message_id,
                    sender_id=sender_id,
                    sender_name=sender_name,
                    timestamp=msg_ts,
                    summary_text=early_summary,
                    urls=urls,
                    image_hashes=image_hashes,
                    image_phashes=image_phashes,
                    image_categories=image_categories,
                )

        # 2.5 释放主工作槽位，在独立等待池异步等待宿主 VLM 落库，避免慢图阻塞纯文本/L0 消息
        if need_image_wait:
            async with self._image_wait_sem:
                reader = self._ensure_image_reader()
                image_digests = await reader.read_message_digests(
                    self.ctx,
                    message,
                    wait_seconds=float(dcfg.image_wait_seconds),
                    include_phash=bool(dcfg.enable_phash_match),
                )

        async with self._worker_sem:
            if not self.cfg.plugin.enabled:
                return None

            if need_image_wait:
                image_hashes = [item.image_hash for item in image_digests if item.image_hash]
                image_phashes = [item.phash for item in image_digests if item.phash]
                image_categories = [item.category for item in image_digests if item.category]
                urls = _collect_urls_with_images(plain_text, image_digests) if dcfg.enable_url_match else []

                if max_ts >= min_ts:
                    new_urls = [u for u in urls if u not in prev_urls]
                    if new_urls and dcfg.enable_url_match:
                        hit = await asyncio.to_thread(
                            store.find_by_urls,
                            session_id,
                            new_urls,
                            min_ts=min_ts,
                            max_ts=max_ts,
                            exclude_message_id=message_id,
                            same_sender_id=sender_id,
                            same_sender_cutoff_ts=same_sender_cutoff_ts,
                        )
                        if hit is not None:
                            entry, matched_url = hit
                            self._stats["l0_url_hits"] += 1
                            deterministic_hit = _Candidate(
                                entry=entry,
                                match_kind="url",
                                score_desc=f"图内包含同一归一化链接({matched_url[:60]})",
                                deterministic=True,
                            )

                    new_hashes = [h for h in image_hashes if h not in prev_hashes]
                    if deterministic_hit is None and new_hashes and dcfg.enable_exact_hash_match:
                        hit = await asyncio.to_thread(
                            store.find_by_image_hashes,
                            session_id,
                            new_hashes,
                            min_ts=min_ts,
                            max_ts=max_ts,
                            exclude_message_id=message_id,
                            same_sender_id=sender_id,
                            same_sender_cutoff_ts=same_sender_cutoff_ts,
                        )
                        if hit is not None:
                            entry, _ = hit
                            self._stats["l0_hash_hits"] += 1
                            deterministic_hit = _Candidate(
                                entry=entry,
                                match_kind="image_hash",
                                score_desc="同群完全相同原图(SHA-256一致)",
                                deterministic=True,
                            )

                    new_phashes = [p for p in image_phashes if p not in prev_phashes]
                    if deterministic_hit is None and new_phashes and dcfg.enable_phash_match:
                        max_dist = max(int(dcfg.phash_strict_distance), int(dcfg.phash_review_distance))
                        hit = await asyncio.to_thread(
                            store.find_by_phash,
                            session_id,
                            new_phashes,
                            max_distance=max_dist,
                            min_ts=min_ts,
                            max_ts=max_ts,
                            exclude_message_id=message_id,
                            same_sender_id=sender_id,
                            same_sender_cutoff_ts=same_sender_cutoff_ts,
                        )
                        if hit is not None:
                            entry, dist = hit
                            if dist <= int(dcfg.phash_strict_distance):
                                self._stats["l0_phash_hits"] += 1
                                deterministic_hit = _Candidate(
                                    entry=entry,
                                    match_kind="phash_strict",
                                    score_desc=f"同图高度视觉一致(dHash距离={dist}/64)",
                                    deterministic=True,
                                )
                            elif dist <= int(dcfg.phash_review_distance):
                                seen_ids = {c.entry.entry_id for c in review_candidates}
                                if entry.entry_id not in seen_ids:
                                    review_candidates.append(
                                        _Candidate(
                                            entry=entry,
                                            match_kind="phash_decision",
                                            score_desc=f"疑似相似旧图(dHash距离={dist}/64)",
                                            deterministic=False,
                                        )
                                    )

            semantic_text = build_semantic_index_text(
                plain_text,
                image_digests,
                dcfg.skip_vector_image_categories,
                min_text_length=dcfg.min_text_length,
                min_image_description_length=dcfg.min_image_description_length,
            )
            summary_text = build_display_summary(plain_text, image_digests, urls)

            if not urls and not image_hashes and not image_phashes and not semantic_text:
                return None

            # 3. L1 向量生成与粗召回（L0 已确定命中时省去 Embedding 调用）
            embedding_blob: bytes | None = None
            embedding_dim = 0
            if deterministic_hit is None and semantic_text and dcfg.enable_vector_match:
                vec = await self._compute_embedding(semantic_text)
                if vec:
                    embedding_blob = pack_vector(vec)
                    embedding_dim = len(vec)
                    if max_ts >= min_ts:
                        vec_hits = await asyncio.to_thread(
                            store.find_by_vector,
                            session_id,
                            embedding_blob,
                            query_dim=embedding_dim,
                            threshold=float(dcfg.vector_threshold),
                            top_k=int(dcfg.vector_top_k),
                            min_ts=min_ts,
                            max_ts=max_ts,
                            exclude_message_id=message_id,
                            same_sender_id=sender_id,
                            same_sender_cutoff_ts=same_sender_cutoff_ts,
                        )
                        if vec_hits:
                            self._stats["l1_vector_recalls"] += 1
                            seen_ids = {c.entry.entry_id for c in review_candidates}
                            for entry, sim in vec_hits:
                                if entry.entry_id not in seen_ids:
                                    seen_ids.add(entry.entry_id)
                                    review_candidates.append(
                                        _Candidate(
                                            entry=entry,
                                            match_kind="vector_decision",
                                            score_desc=f"语义向量相似度={sim:.3f}",
                                            deterministic=False,
                                        )
                                    )

            # 4. 写入本地群索引（先查后存，避免匹配自身）
            await asyncio.to_thread(
                store.upsert_entry,
                session_id=session_id,
                message_id=message_id,
                sender_id=sender_id,
                sender_name=sender_name,
                timestamp=msg_ts,
                summary_text=summary_text,
                urls=urls,
                image_hashes=image_hashes,
                image_phashes=image_phashes,
                image_categories=image_categories,
                embedding_blob=embedding_blob,
                embedding_dim=embedding_dim,
            )
            self._stats["indexed"] += 1
            # 若存在仍未完成 VLM 的图片（如短等待超窗或 image_wait_seconds=0），登记该群等待后续懒补录
            if (
                has_images
                and embedding_blob is None
                and any(not item.description and not item.is_refused for item in image_digests)
            ):
                self._mark_session_pending_images(session_id)
            await self._maybe_prune_session(session_id, msg_ts)

            if index_only:
                return None

            # 5. L2 Decision 精判确认
            confirmed: Optional[_Candidate] = None
            decision_prob = 1.0
            decision_label = "deterministic"

            if deterministic_hit is not None:
                if self.cfg.decision.verify_deterministic_hits and self._decision_client is not None:
                    confirmed, decision_label, decision_prob = await self._verify_with_decision(
                        current_sender=sender_name,
                        current_summary=summary_text,
                        current_image_hashes=image_hashes,
                        msg_ts=msg_ts,
                        candidates=[deterministic_hit],
                    )
                else:
                    confirmed = deterministic_hit
            elif review_candidates:
                if self.cfg.decision.enabled and self._decision_client is not None:
                    confirmed, decision_label, decision_prob = await self._verify_with_decision(
                        current_sender=sender_name,
                        current_summary=summary_text,
                        current_image_hashes=image_hashes,
                        msg_ts=msg_ts,
                        candidates=review_candidates[: max(1, int(dcfg.vector_top_k))],
                    )

            if confirmed is None:
                return None

            # 6. L3 冷却 / 事件去重 / 原生频率静默检查 + 人设吐槽
            now_mono = time.monotonic()
            rcfg = self.cfg.roast
            last_group = self._group_last_roast.get(session_id, 0.0)
            if last_group > 0 and now_mono - last_group < float(rcfg.group_cooldown_seconds):
                self._stats["skipped_cooldown"] += 1
                return {"triggered": False, "reason": "group_cooldown", "match_kind": confirmed.match_kind}

            dedup_key = (session_id, confirmed.entry.entry_id)
            last_event = self._event_last_roast.get(dedup_key, 0.0)
            if last_event > 0 and now_mono - last_event < float(rcfg.event_dedup_seconds):
                self._stats["skipped_cooldown"] += 1
                return {"triggered": False, "reason": "event_dedup", "match_kind": confirmed.match_kind}

            if self.cfg.scope.respect_zero_frequency and await self._is_frequency_zero(session_id):
                self._stats["skipped_quiet"] += 1
                return {"triggered": False, "reason": "zero_frequency", "match_kind": confirmed.match_kind}

            elapsed = max(0.0, msg_ts - confirmed.entry.timestamp)
            origin_summary = await self._resolve_display_summary(
                confirmed.entry.summary_text,
                confirmed.entry.image_hashes,
            )
            resolved_current_summary = await self._resolve_display_summary(summary_text, image_hashes)
            if not resolved_current_summary.strip() and origin_summary:
                resolved_current_summary = origin_summary

            fact = MarsFactCard(
                current_sender=sender_name,
                origin_sender=confirmed.entry.sender_name,
                elapsed_seconds=elapsed,
                match_kind=confirmed.match_kind,
                current_summary=resolved_current_summary,
                origin_summary=origin_summary,
                same_sender=bool(sender_id and confirmed.entry.sender_id == sender_id),
            )

            if rcfg.observe_only:
                self._stats["observed_only"] += 1
                self._record_event_dedup(dedup_key, now_mono)
                self._log_info(
                    "[仅观察] 火星命中 session=%s kind=%s label=%s prob=%.2f elapsed=%s",
                    session_id[:16],
                    confirmed.match_kind,
                    decision_label,
                    decision_prob,
                    format_elapsed_zh(elapsed),
                )
                return {
                    "triggered": False,
                    "reason": "observe_only",
                    "match_kind": confirmed.match_kind,
                    "label": decision_label,
                    "probability": decision_prob,
                }

            roast_text = await self._roaster.generate(self.ctx, rcfg, fact, logger=self._logger())
            if not roast_text:
                failure_cooldown = min(60.0, float(rcfg.group_cooldown_seconds))
                self._group_last_roast[session_id] = max(
                    1e-6,
                    now_mono - (float(rcfg.group_cooldown_seconds) - failure_cooldown),
                )
                self._log_warning("火星命中但吐槽模型未返回文本 session=%s kind=%s", session_id[:16], confirmed.match_kind)
                return {"triggered": False, "reason": "roast_empty", "match_kind": confirmed.match_kind}

            sent = await self._send_roast(session_id, roast_text, reply_message_id=message_id)
            self._log_info(
                "火星命中 session=%s kind=%s label=%s prob=%.2f elapsed=%s sent=%s",
                session_id[:16],
                confirmed.match_kind,
                decision_label,
                decision_prob,
                format_elapsed_zh(elapsed),
                sent,
            )
            if sent:
                self._stats["roasts_sent"] += 1
                self._group_last_roast[session_id] = now_mono
                self._record_event_dedup(dedup_key, now_mono)
                note_summary = f"原发：{fact.origin_sender or '群友'}，距今 {format_elapsed_zh(elapsed)}"
                if fact.origin_summary:
                    note_summary += f"，内容：{fact.origin_summary[:60]}"
                self._record_recent_roast(session_id, now_mono, note_summary)
                return {
                    "triggered": True,
                    "roast": roast_text,
                    "match_kind": confirmed.match_kind,
                    "label": decision_label,
                    "probability": decision_prob,
                    "origin_message_id": confirmed.entry.message_id,
                }
            return {"triggered": False, "reason": "send_failed", "match_kind": confirmed.match_kind}

    def _record_event_dedup(self, key: tuple[str, int], now_mono: float) -> None:
        self._event_last_roast[key] = now_mono
        self._event_last_roast.move_to_end(key)
        while len(self._event_last_roast) > _MAX_EVENT_DEDUP_CACHE:
            self._event_last_roast.popitem(last=False)

    def _record_recent_roast(self, session_id: str, now_mono: float, summary: str) -> None:
        self._recent_roasts[session_id] = (now_mono, summary)
        self._recent_roasts.move_to_end(session_id)
        while len(self._recent_roasts) > _MAX_RECENT_ROASTS:
            self._recent_roasts.popitem(last=False)

    def _mark_session_pending_images(self, session_id: str) -> None:
        self._sessions_with_pending_images[session_id] = time.monotonic()
        self._sessions_with_pending_images.move_to_end(session_id)
        while len(self._sessions_with_pending_images) > _MAX_PENDING_SESSIONS:
            self._sessions_with_pending_images.popitem(last=False)

    def _mark_backfill_skipped(self, entry_id: int) -> None:
        self._backfill_skipped_entry_ids[entry_id] = time.monotonic()
        self._backfill_skipped_entry_ids.move_to_end(entry_id)
        while len(self._backfill_skipped_entry_ids) > _MAX_SKIPPED_BACKFILL_IDS:
            self._backfill_skipped_entry_ids.popitem(last=False)

    def _schedule_lazy_backfill(self, session_id: str, *, force: bool = False) -> Optional[asyncio.Task[int]]:
        if not self.cfg.plugin.enabled or not session_id:
            return None
        if session_id in self._backfill_running or len(self._bg_tasks) >= _MAX_BG_TASKS:
            return None
        now_mono = time.monotonic()
        last_run = self._backfill_last_run.get(session_id, 0.0)
        if not force and last_run > 0 and now_mono - last_run < _BACKFILL_THROTTLE_SECONDS:
            return None
        self._backfill_running.add(session_id)
        self._backfill_last_run[session_id] = now_mono
        task = asyncio.create_task(self._run_lazy_backfill_guarded(session_id), name="slowpoke_lazy_backfill")
        self._bg_tasks.add(task)  # type: ignore[arg-type]
        task.add_done_callback(self._bg_tasks.discard)  # type: ignore[arg-type]
        return task

    async def _run_lazy_backfill_guarded(self, session_id: str) -> int:
        try:
            return await self.backfill_pending_images(session_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log_warning("火星待补全图片懒补录异常（%s）", type(exc).__name__)
            return 0
        finally:
            self._backfill_running.discard(session_id)

    async def backfill_pending_images(self, session_id: str, *, now_ts: float | None = None) -> int:
        """零轮询懒补录：查一次宿主 Images 表，有新落库的 VLM 描述就补齐历史索引与向量，没有就算了。"""
        if not self.cfg.plugin.enabled or not session_id:
            return 0
        current_ts = time.time() if now_ts is None else float(now_ts)
        min_ts = current_ts - _BACKFILL_LOOKBACK_SECONDS
        store = self._ensure_store()
        reader = self._ensure_image_reader()
        dcfg = self.cfg.detection

        async with self._worker_sem:
            pending = await asyncio.to_thread(
                store.find_pending_image_entries,
                session_id,
                min_ts=min_ts,
                limit=_BACKFILL_BATCH_LIMIT,
            )
            candidates = [entry for entry in pending if entry.entry_id not in self._backfill_skipped_entry_ids]
            if not candidates:
                self._sessions_with_pending_images.pop(session_id, None)
                return 0

            updated_count = 0
            still_waiting = False
            for entry in candidates:
                digests: list[ImageDigest] = []
                entry_has_pending = False
                for ordinal, img_hash in enumerate(entry.image_hashes, start=1):
                    row = await reader.fetch_image_row(self.ctx, img_hash)
                    if not isinstance(row, dict):
                        entry_has_pending = True
                        continue
                    if row.get("is_banned"):
                        continue
                    if not is_vlm_row_processed(row):
                        entry_has_pending = True
                        continue
                    desc = str(row.get("description") or "").strip()
                    refused = looks_like_refusal(desc)
                    if refused:
                        desc = ""
                    cat, body_desc = parse_category_and_body(desc)
                    digests.append(
                        ImageDigest(
                            ordinal=ordinal,
                            image_hash=img_hash,
                            phash="",
                            category=cat,
                            description=desc,
                            body_description=body_desc or desc,
                            is_banned=False,
                            is_refused=refused,
                        )
                    )

                if entry_has_pending:
                    still_waiting = True
                if not digests:
                    if not entry_has_pending:
                        self._mark_backfill_skipped(entry.entry_id)
                    continue

                urls = _collect_urls_with_images(entry.summary_text, digests) if dcfg.enable_url_match else []
                summary_text = build_display_summary(entry.summary_text, digests, urls)
                semantic_text = build_semantic_index_text(
                    entry.summary_text,
                    digests,
                    dcfg.skip_vector_image_categories,
                    min_text_length=dcfg.min_text_length,
                    min_image_description_length=dcfg.min_image_description_length,
                )
                embedding_blob: bytes | None = None
                embedding_dim = 0
                if semantic_text and dcfg.enable_vector_match:
                    vec = await self._compute_embedding(semantic_text)
                    if vec:
                        embedding_blob = pack_vector(vec)
                        embedding_dim = len(vec)

                if summary_text or urls or embedding_blob is not None:
                    ok = await asyncio.to_thread(
                        store.update_entry_enrichment,
                        entry.entry_id,
                        session_id=session_id,
                        timestamp=entry.timestamp,
                        summary_text=summary_text,
                        urls=urls,
                        image_categories=[d.category for d in digests if d.category],
                        embedding_blob=embedding_blob,
                        embedding_dim=embedding_dim,
                    )
                    if ok:
                        updated_count += 1
                        self._stats["lazy_backfilled"] += 1
                    if embedding_blob is None and not entry_has_pending:
                        self._mark_backfill_skipped(entry.entry_id)
                elif not entry_has_pending:
                    self._mark_backfill_skipped(entry.entry_id)

            if not still_waiting:
                self._sessions_with_pending_images.pop(session_id, None)
            return updated_count

    async def _maybe_prune_session(self, session_id: str, now_ts: float) -> None:
        count = self._session_insert_counts.get(session_id, 0) + 1
        if count >= _PRUNE_INTERVAL:
            self._session_insert_counts[session_id] = 0
            store = self._ensure_store()
            dcfg = self.cfg.detection
            await asyncio.to_thread(
                store.prune_session,
                session_id,
                max_age_seconds=float(dcfg.max_age_days) * 86400.0,
                max_records=int(dcfg.max_records_per_session),
                now=now_ts,
            )
        else:
            self._session_insert_counts[session_id] = count

    async def _resolve_display_summary(self, summary_text: str, image_hashes: Sequence[str]) -> str:
        if summary_text.strip() or not image_hashes:
            return summary_text
        reader = self._ensure_image_reader()
        parts: list[str] = []
        for image_hash in image_hashes[:2]:
            row = await reader.fetch_image_row(self.ctx, image_hash)
            if not isinstance(row, dict) or row.get("is_banned") or not is_vlm_row_processed(row):
                continue
            desc = str(row.get("description") or "").strip()
            if desc and not looks_like_refusal(desc):
                parts.append(strip_ui_chrome_for_embedding(desc)[:480])
        if parts:
            return " / ".join(parts)[:600]
        return summary_text

    async def _verify_with_decision(
        self,
        *,
        current_sender: str,
        current_summary: str,
        current_image_hashes: Sequence[str] = (),
        msg_ts: float,
        candidates: list[_Candidate],
    ) -> tuple[Optional[_Candidate], str, float]:
        client = self._decision_client
        if client is None or not candidates:
            return None, "no_client", 0.0

        resolved_current = await self._resolve_display_summary(current_summary, current_image_hashes)
        cid_map: dict[str, _Candidate] = {}
        payload_candidates: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates, start=1):
            cid = f"c{idx}"
            cid_map[cid] = cand
            cand_summary = await self._resolve_display_summary(
                cand.entry.summary_text,
                cand.entry.image_hashes,
            )
            payload_candidates.append(
                {
                    "candidate_id": cid,
                    "age": format_elapsed_zh(max(0.0, msg_ts - cand.entry.timestamp)),
                    "sender": cand.entry.sender_name,
                    "signal": cand.score_desc,
                    "summary": cand_summary[:600],
                }
            )

        state = {
            "current": {
                "sender": current_sender,
                "summary": resolved_current[:600],
            },
            "candidates": payload_candidates,
        }
        candidate_ids = list(cid_map.keys())
        self._stats["l2_decision_calls"] += 1
        judgment = await client.judge(state, candidate_ids, logger=self._logger())
        if judgment is None:
            return None, "error", 0.0
        if judgment.is_mars(float(self.cfg.decision.min_confidence)):
            self._stats["l2_decision_mars"] += 1
            chosen = cid_map.get(judgment.matched_candidate_id) or candidates[0]
            return chosen, judgment.label, judgment.probability

        self._stats["l2_decision_rejected"] += 1
        return None, judgment.label, judgment.probability

    # ------------------------------------------------------------------ 纯官方 MaiBot SDK 能力调用

    async def _is_frequency_zero(self, session_id: str) -> bool:
        freq = getattr(getattr(self, "ctx", None), "frequency", None)
        if freq is None or not hasattr(freq, "get_adjust"):
            return False
        try:
            raw = await freq.get_adjust(session_id)
        except Exception:
            return False
        if isinstance(raw, dict):
            val = raw.get("adjust", raw.get("value", raw.get("result")))
        else:
            val = raw
        try:
            return val is not None and float(val) <= 0.0
        except (TypeError, ValueError):
            return False

    async def _compute_embedding(self, text: str) -> list[float]:
        task_name = self.cfg.detection.embedding_task or "embedding"
        llm = getattr(getattr(self, "ctx", None), "llm", None)
        raw: Any = None
        try:
            if llm is not None and hasattr(llm, "embed"):
                try:
                    raw = await llm.embed(text=text, task_name=task_name)
                except TypeError:
                    call_cap = getattr(getattr(self, "ctx", None), "call_capability", None)
                    if callable(call_cap):
                        raw = await call_cap("llm.embed", text=text, task_name=task_name)
            else:
                call_cap = getattr(getattr(self, "ctx", None), "call_capability", None)
                if callable(call_cap):
                    raw = await call_cap("llm.embed", text=text, task_name=task_name)
        except Exception as exc:
            self._log_warning("火星向量嵌入调用失败（%s）", type(exc).__name__)
            return []
        data = _unwrap_dict(raw)
        vec = data.get("embedding")
        if isinstance(vec, list) and vec:
            return [float(x) for x in vec]
        return []

    async def _send_roast(self, stream_id: str, text: str, *, reply_message_id: str = "") -> bool:
        send = getattr(getattr(self, "ctx", None), "send", None)
        if send is None:
            return False
        rcfg = self.cfg.roast

        # MaiBot 1.5 的 send.text 能力不透传 reply_message，传入 set_reply=True 会被 SendService 拒绝；
        # 需要引用回复时走官方 send.hybrid 的 ReplyComponent + TextComponent，失败则平滑回退纯文本发送。
        if rcfg.set_reply and reply_message_id and hasattr(send, "hybrid"):
            try:
                res = await send.hybrid(
                    segments=[
                        {"type": "reply", "data": {"target_message_id": reply_message_id}},
                        {"type": "text", "data": text},
                    ],
                    stream_id=stream_id,
                    processed_plain_text=text,
                    sync_to_maisaka_history=bool(rcfg.sync_to_maisaka_history),
                )
                ok = bool(res.get("sent", res.get("success", False))) if isinstance(res, dict) else bool(res)
                if ok:
                    return True
                self._log_warning("火星引用吐槽 send.hybrid 返回未成功，回退普通文本发送")
            except Exception as exc:
                self._log_warning("火星引用吐槽 send.hybrid 失败，回退普通文本发送（%s）", type(exc).__name__)

        if not hasattr(send, "text"):
            return False
        try:
            res = await send.text(
                text=text,
                stream_id=stream_id,
                set_reply=False,
                sync_to_maisaka_history=bool(rcfg.sync_to_maisaka_history),
            )
            if isinstance(res, dict):
                return bool(res.get("sent", res.get("success", False)))
            return bool(res)
        except Exception as exc:
            self._log_warning("火星吐槽发送失败（%s）", type(exc).__name__)
            return False

    # ------------------------------------------------------------------ 群聊管理命令与只读状态 API

    @Command(
        "mars_enable",
        description="为当前群聊开启火星检测",
        pattern=r"^\s*(?:@\S+\s*)?[/／]?火星救援\s*开启\s*$",
        permission="operator",
    )
    async def cmd_enable(
        self,
        stream_id: str = "",
        group_id: str = "",
        message: Optional[dict[str, Any]] = None,
        **_kwargs: Any,
    ) -> Tuple[bool, str, int]:
        gid = str(group_id or "").strip() or (_extract_group_id(message) if isinstance(message, dict) else "")
        sid = str(stream_id or "").strip() or (_extract_session_id(message) if isinstance(message, dict) else "")
        if not gid:
            reply = "火星检测仅支持群聊使用。"
            if sid:
                await self.ctx.send.text(text=reply, stream_id=sid)
            return True, reply, 2
        blacklist = {str(x).strip() for x in self.cfg.scope.blacklist_groups if str(x).strip()}
        if gid in blacklist:
            reply = "本群位于配置黑名单（blacklist_groups）中，需先从配置黑名单移除后才会生效。"
            if sid:
                await self.ctx.send.text(text=reply, stream_id=sid)
            return True, reply, 2
        await asyncio.to_thread(self._ensure_store().set_group_override, gid, True)
        model_label = self.cfg.roast.model_name or self.cfg.roast.task_name or "fast_model"
        reply = f"已为本群开启火星检测（吐槽模型：{model_label}，Decision：{self.cfg.decision.provider}/{self.cfg.decision.model}）。"
        if sid:
            await self.ctx.send.text(text=reply, stream_id=sid)
        return True, reply, 2

    @Command(
        "mars_disable",
        description="为当前群聊关闭火星检测",
        pattern=r"^\s*(?:@\S+\s*)?[/／]?火星救援\s*关闭\s*$",
        permission="operator",
    )
    async def cmd_disable(
        self,
        stream_id: str = "",
        group_id: str = "",
        message: Optional[dict[str, Any]] = None,
        **_kwargs: Any,
    ) -> Tuple[bool, str, int]:
        gid = str(group_id or "").strip() or (_extract_group_id(message) if isinstance(message, dict) else "")
        sid = str(stream_id or "").strip() or (_extract_session_id(message) if isinstance(message, dict) else "")
        if not gid:
            reply = "火星检测仅支持群聊使用。"
            if sid:
                await self.ctx.send.text(text=reply, stream_id=sid)
            return True, reply, 2
        await asyncio.to_thread(self._ensure_store().set_group_override, gid, False)
        reply = "已为本群关闭火星检测。"
        if sid:
            await self.ctx.send.text(text=reply, stream_id=sid)
        return True, reply, 2

    @Command(
        "mars_status",
        description="查看火星检测当前群状态与统计计数",
        pattern=r"^\s*(?:@\S+\s*)?[/／]?火星救援\s*$",
        permission="public",
    )
    async def cmd_status(
        self,
        stream_id: str = "",
        group_id: str = "",
        message: Optional[dict[str, Any]] = None,
        **_kwargs: Any,
    ) -> Tuple[bool, str, int]:
        gid = str(group_id or "").strip() or (_extract_group_id(message) if isinstance(message, dict) else "")
        sid = str(stream_id or "").strip() or (_extract_session_id(message) if isinstance(message, dict) else "")
        snap = await self.api_get_status(session_id=sid, group_id=gid)
        enabled_str = "已开启" if snap["group_enabled"] else "未开启"
        decision_str = (
            f"{snap['decision_provider']}/{snap['decision_model']}（{'就绪' if snap['decision_ready'] else '未就绪'}）"
            if snap["decision_enabled"]
            else "已关闭"
        )
        text = (
            f"火星检测状态：本群{enabled_str}（全局模式={snap['scope_mode']}）\n"
            f"本群索引：{snap['session_entries']} 条 / 全局 {snap['total_entries']} 条\n"
            f"Decision：{decision_str}\n"
            f"吐槽模型：{snap['roast_model']}（观察模式={'开' if snap['observe_only'] else '关'}）\n"
            f"统计：入库 {snap['stats']['indexed']} | L0(URL={snap['stats']['l0_url_hits']}/图哈希={snap['stats']['l0_hash_hits']}/pHash={snap['stats']['l0_phash_hits']}) | "
            f"向量召回 {snap['stats']['l1_vector_recalls']} | Decision {snap['stats']['l2_decision_calls']}(命中 {snap['stats']['l2_decision_mars']}/过滤 {snap['stats']['l2_decision_rejected']}) | "
            f"已吐槽 {snap['stats']['roasts_sent']}"
        )
        if sid:
            await self.ctx.send.text(text=text, stream_id=sid)
        return True, text, 2

    @API(
        "get_status",
        description="只读查询火星检测插件状态与统计。",
        public=True,
        timeout_ms=2000,
    )
    async def api_get_status(self, session_id: str = "", group_id: str = "") -> dict[str, Any]:
        store = self._ensure_store()
        sid = str(session_id or "").strip()
        gid = str(group_id or "").strip()
        session_entries = await asyncio.to_thread(store.count_entries, sid) if sid else 0
        total_entries = await asyncio.to_thread(store.count_entries)
        return {
            "enabled": bool(self.cfg.plugin.enabled),
            "scope_mode": self.cfg.scope.mode,
            "group_enabled": self._is_group_enabled(gid) if gid else False,
            "session_entries": session_entries,
            "total_entries": total_entries,
            "decision_enabled": bool(self.cfg.decision.enabled),
            "decision_ready": self._decision_client is not None,
            "decision_provider": self.cfg.decision.provider,
            "decision_model": self.cfg.decision.model,
            "roast_model": self.cfg.roast.model_name or self.cfg.roast.task_name or "fast_model",
            "observe_only": bool(self.cfg.roast.observe_only),
            "stats": dict(self._stats),
        }

    def _logger(self) -> Any:
        return getattr(getattr(self, "ctx", None), "logger", None)

    def _log_info(self, msg: str, *args: Any) -> None:
        logger = self._logger()
        if logger is not None and hasattr(logger, "info"):
            logger.info(msg, *args)

    def _log_warning(self, msg: str, *args: Any) -> None:
        logger = self._logger()
        if logger is not None and hasattr(logger, "warning"):
            logger.warning(msg, *args)


def create_plugin() -> MarsDetectorPlugin:
    """创建火星检测插件实例。"""
    return MarsDetectorPlugin()
