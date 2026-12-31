"""纯原生 MaiBot 1.5 图片摘要读取器：复用宿主 Images 表首看图转文与本地 dHash，零第三方插件依赖。"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
import time
from typing import Any, Iterator, Optional, Sequence

from PIL import Image, ImageOps

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CATEGORY_PREFIX_RE = re.compile(r"^\s*【([^】\n]{1,12})】\s*")
_REFUSAL_RE = re.compile(
    r"^\s*(?:抱歉|对不起|很抱歉|无法描述|不便描述|不能描述|拒绝描述|sorry|i\s+(?:cannot|can't|am unable))",
    re.I,
)
_POLL_BACKOFF_SECONDS = (0.08, 0.15, 0.25, 0.4, 0.7, 1.0, 1.5, 2.0)
_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_PIXELS = 25_000_000


@dataclass(frozen=True)
class ImageDigest:
    """单张入站图片的安全只读特征摘要（供火星检测使用）。"""

    ordinal: int
    image_hash: str
    phash: str
    category: str
    description: str
    body_description: str
    is_banned: bool = False
    is_refused: bool = False


def normalize_sha256(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if _SHA256_RE.fullmatch(text) else ""


def unwrap_db_row(raw: Any) -> Optional[dict[str, Any]]:
    """兼容真实 MaiBot SDK database.get 返回结构与测试桩。"""
    if not isinstance(raw, dict):
        return None
    if raw.get("success") is False:
        return None
    for key in ("data", "result", "record", "row"):
        val = raw.get(key)
        if isinstance(val, dict):
            return val
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val[0]
    if "image_hash" in raw or "description" in raw:
        return raw
    return None


def parse_category_and_body(description: str) -> tuple[str, str]:
    """解析可选的首行 `【分类】` 标签；普通 MaiBot 默认描述无标签时 category 返回空串。"""
    text = str(description or "").strip()
    if not text:
        return "", ""
    m = _CATEGORY_PREFIX_RE.match(text)
    if not m:
        return "", text
    return m.group(1).strip(), text[m.end() :].strip()


def looks_like_refusal(description: str) -> bool:
    text = str(description or "").strip()
    if not text:
        return False
    _, body = parse_category_and_body(text)
    return bool(_REFUSAL_RE.match(body or text))


def compute_dhash_from_bytes(raw: bytes) -> str:
    """从图片字节计算 64 位感知差分哈希（dHash，16 位小写十六进制）。"""
    if not raw or len(raw) > _MAX_IMAGE_BYTES:
        return ""
    try:
        with Image.open(BytesIO(raw)) as img:
            if img.width <= 0 or img.height <= 0 or img.width * img.height > _MAX_IMAGE_PIXELS:
                return ""
            normalized = ImageOps.exif_transpose(img).convert("L")
            resized = normalized.resize((9, 8), Image.Resampling.LANCZOS)
            pixels = (
                list(resized.get_flattened_data())
                if hasattr(resized, "get_flattened_data")
                else list(resized.getdata())
            )
    except Exception:
        return ""
    if len(pixels) != 72:
        return ""
    p_min = min(pixels)
    p_max = max(pixels)
    if p_max - p_min < 16:
        return ""
    mean = sum(pixels) / 72.0
    variance = sum((p - mean) ** 2 for p in pixels) / 72.0
    if variance < 25.0:
        return ""
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    pop = bits.bit_count()
    if pop < 4 or pop > 60:
        return ""
    return f"{bits:016x}"


def compute_dhash_from_path(path: Path) -> str:
    try:
        if not path.is_file() or path.stat().st_size > _MAX_IMAGE_BYTES:
            return ""
        return compute_dhash_from_bytes(path.read_bytes())
    except Exception:
        return ""


def discover_maibot_root(*hints: Path | None) -> Optional[Path]:
    """向上探测 MaiBot 根目录（同时含 bot.py 与 data/ 目录）。"""
    for hint in (*hints, Path(__file__).resolve().parent):
        if hint is None:
            continue
        try:
            cur = hint.resolve()
        except OSError:
            continue
        if cur.is_file():
            cur = cur.parent
        for _ in range(8):
            if (cur / "bot.py").is_file() and (cur / "data").is_dir():
                return cur
            if cur.parent == cur:
                break
            cur = cur.parent
    return None


def resolve_safe_image_path(full_path: str, image_hash: str, root: Optional[Path]) -> Optional[Path]:
    """严格限定在 MaiBot `data/images` 目录内定位图片原件，防止路径穿越。"""
    if root is None:
        return None
    images_dir = (root / "data" / "images").resolve()
    if not images_dir.is_dir():
        return None

    candidates: list[Path] = []
    raw_path = str(full_path or "").strip()
    if raw_path:
        p = Path(raw_path)
        candidates.append(p if p.is_absolute() else (root / p))
    norm_hash = normalize_sha256(image_hash)
    if norm_hash:
        for ext in ("png", "jpeg", "jpg", "webp", "gif", "bmp"):
            candidates.append(images_dir / f"{norm_hash}.{ext}")

    for cand in candidates:
        try:
            resolved = cand.expanduser().resolve(strict=False)
            resolved.relative_to(images_dir)
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            return resolved
    return None


def iter_raw_image_components(raw_message: Any) -> Iterator[dict[str, Any]]:
    """提取标准 MaiBot `raw_message` 中的顶层图片组件。"""
    if not isinstance(raw_message, list):
        return
    for item in raw_message:
        if isinstance(item, dict) and str(item.get("type") or "").strip().lower() == "image":
            yield item


def extract_image_hash_and_bytes(component: dict[str, Any]) -> tuple[str, bytes]:
    """从标准 MaiBot 图片组件提取 SHA-256 哈希与可选内联字节。"""
    digest = normalize_sha256(component.get("hash") or component.get("image_hash") or "")
    raw_bytes = b""
    b64 = component.get("binary_data_base64")
    if isinstance(b64, str) and b64:
        try:
            raw_bytes = base64.b64decode(b64)
        except Exception:
            raw_bytes = b""
    if not digest and raw_bytes:
        digest = hashlib.sha256(raw_bytes).hexdigest()
    # 兼容某些测试桩或宿主把哈希放在 data 字段的情形
    if not digest:
        digest = normalize_sha256(component.get("data"))
    return digest, raw_bytes


class _HashPollState:
    __slots__ = ("event", "task", "row", "poll_limit")

    def __init__(self, poll_limit: float) -> None:
        self.event = asyncio.Event()
        self.task: Optional[asyncio.Task[None]] = None
        self.row: Optional[dict[str, Any]] = None
        self.poll_limit = poll_limit


def is_vlm_row_processed(row: Optional[dict[str, Any]]) -> bool:
    """判断宿主 Images 行是否已完成图转文（兼容无 vlm_processed 字段的旧版表结构）。"""
    if not isinstance(row, dict):
        return False
    if "vlm_processed" in row:
        return bool(row.get("vlm_processed"))
    return bool(str(row.get("description") or "").strip())


def _is_terminal_image_row(row: Optional[dict[str, Any]]) -> bool:
    return isinstance(row, dict) and (is_vlm_row_processed(row) or bool(row.get("is_banned")))


class NativeImageReader:
    """基于 MaiBot 官方 `database.get(Images)` 与 `image.get_by_hash` 的图片摘要读取器（同 hash 合并等待，零 VLM 重复调用）。"""

    def __init__(self, *, root_hints: Sequence[Path | None] = ()) -> None:
        self._root = discover_maibot_root(*root_hints)
        self._watchers: dict[str, _HashPollState] = {}

    async def close(self) -> None:
        tasks = [w.task for w in self._watchers.values() if w.task is not None and not w.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._watchers.clear()

    @staticmethod
    async def fetch_image_bytes(ctx: Any, image_hash: str) -> bytes:
        """优先通过官方 `image.get_by_hash` 能力读取图片字节，避免硬依赖宿主本地目录。"""
        call_cap = getattr(ctx, "call_capability", None)
        if not callable(call_cap):
            return b""
        norm_hash = normalize_sha256(image_hash)
        if not norm_hash:
            return b""
        try:
            raw = await call_cap("image.get_by_hash", hash=norm_hash)
        except Exception:
            return b""
        if not isinstance(raw, dict):
            return b""
        if raw.get("success") is False:
            return b""
        item = raw.get("image") if isinstance(raw.get("image"), dict) else raw
        b64 = item.get("base64") or item.get("binary_data_base64")
        if not isinstance(b64, str) or not b64:
            return b""
        try:
            return base64.b64decode(b64)
        except Exception:
            return b""

    @staticmethod
    async def fetch_image_row(ctx: Any, image_hash: str) -> Optional[dict[str, Any]]:
        db = getattr(ctx, "db", None)
        if db is None or not hasattr(db, "get"):
            return None
        norm_hash = normalize_sha256(image_hash)
        if not norm_hash:
            return None
        try:
            raw = await db.get(
                model_name="Images",
                filters={"image_hash": norm_hash, "image_type": "image"},
                single_result=True,
                limit=1,
            )
        except Exception:
            return None
        row = unwrap_db_row(raw)
        if row is None:
            return None
        if normalize_sha256(row.get("image_hash")) not in ("", norm_hash):
            return None
        return row

    async def wait_image_row(
        self,
        ctx: Any,
        image_hash: str,
        *,
        deadline: float,
    ) -> Optional[dict[str, Any]]:
        """按共享截止时间合并轮询宿主 `Images` 表，等待原生 VLM 完成图转文。"""
        norm_hash = normalize_sha256(image_hash)
        if not norm_hash:
            return None

        first = await self.fetch_image_row(ctx, norm_hash)
        if _is_terminal_image_row(first):
            return first
        if deadline <= time.monotonic():
            return first

        watch = self._watchers.get(norm_hash)
        if (
            watch is None
            or (watch.task is not None and watch.task.done() and not _is_terminal_image_row(watch.row))
        ):
            poll_limit = max(deadline, time.monotonic() + 15.0)
            watch = _HashPollState(poll_limit=poll_limit)
            self._watchers[norm_hash] = watch
            watch.task = asyncio.create_task(self._poll_loop(ctx, norm_hash, watch))
            watch.task.add_done_callback(lambda _t, h=norm_hash, w=watch: self._cleanup_watch(h, w))
        elif deadline > watch.poll_limit:
            watch.poll_limit = deadline

        remaining = deadline - time.monotonic()
        if remaining > 0 and not watch.event.is_set():
            try:
                await asyncio.wait_for(watch.event.wait(), timeout=remaining)
            except TimeoutError:
                pass
        if _is_terminal_image_row(watch.row):
            return watch.row
        latest = await self.fetch_image_row(ctx, norm_hash)
        return latest or watch.row

    def _cleanup_watch(self, image_hash: str, watch: _HashPollState) -> None:
        if self._watchers.get(image_hash) is watch:
            self._watchers.pop(image_hash, None)

    async def _poll_loop(self, ctx: Any, image_hash: str, watch: _HashPollState) -> None:
        step = 0
        try:
            while True:
                row = await self.fetch_image_row(ctx, image_hash)
                if row is not None:
                    watch.row = row
                    if _is_terminal_image_row(row):
                        watch.event.set()
                        return
                remaining = watch.poll_limit - time.monotonic()
                if remaining <= 0:
                    watch.event.set()
                    return
                delay = _POLL_BACKOFF_SECONDS[min(step, len(_POLL_BACKOFF_SECONDS) - 1)]
                step += 1
                await asyncio.sleep(min(delay, remaining))
        except asyncio.CancelledError:
            raise
        except Exception:
            watch.event.set()

    async def read_message_digests(
        self,
        ctx: Any,
        message: dict[str, Any],
        *,
        wait_seconds: float = 12.0,
        include_phash: bool = True,
    ) -> list[ImageDigest]:
        """提取入站消息中所有有效图片的 SHA-256、dHash 与宿主原生 VLM 描述。"""
        components = list(iter_raw_image_components(message.get("raw_message")))
        if not components:
            return []

        budget = max(0.0, min(120.0, float(wait_seconds or 0.0)))
        deadline = time.monotonic() + budget
        digests: list[ImageDigest] = []

        for ordinal, comp in enumerate(components, start=1):
            image_hash, inline_bytes = extract_image_hash_and_bytes(comp)
            if not image_hash:
                continue

            row = await self.wait_image_row(ctx, image_hash, deadline=deadline)
            is_banned = bool(row.get("is_banned")) if isinstance(row, dict) else False
            if is_banned:
                continue

            description = str(row.get("description") or "").strip() if isinstance(row, dict) else ""
            if isinstance(row, dict) and not is_vlm_row_processed(row):
                description = ""
            refused = looks_like_refusal(description)
            if refused:
                description = ""

            category, body_desc = parse_category_and_body(description)

            phash = ""
            if include_phash:
                img_bytes = inline_bytes
                if not img_bytes and (row is None or not row.get("no_file_flag")):
                    img_bytes = await self.fetch_image_bytes(ctx, image_hash)
                if img_bytes:
                    phash = await asyncio.to_thread(compute_dhash_from_bytes, img_bytes)
                elif isinstance(row, dict) and not row.get("no_file_flag"):
                    safe_path = resolve_safe_image_path(str(row.get("full_path") or ""), image_hash, self._root)
                    if safe_path is not None:
                        phash = await asyncio.to_thread(compute_dhash_from_path, safe_path)

            digests.append(
                ImageDigest(
                    ordinal=ordinal,
                    image_hash=image_hash,
                    phash=phash,
                    category=category,
                    description=description,
                    body_description=body_desc or description,
                    is_banned=False,
                    is_refused=refused,
                )
            )

        return digests
