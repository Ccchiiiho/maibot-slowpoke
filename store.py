"""火星检测本地 SQLite 存储：严格按 session_id 跨群隔离，支持 URL / SHA-256 / dHash / 向量检索与群开关持久化。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Iterable, Optional, Sequence

from .native_memory import fingerprint
from .features import dot_normalized, hamming_distance_hex, unpack_vector

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _np = None


def _group_phash_distance(current: Sequence[str], stored: Sequence[str], limit: int) -> int:
    """同一历史消息内一对一匹配，取覆盖当前全部图片所需的最小距离上限。"""
    if len(current) > len(stored):
        return limit + 1
    if len(current) == 1:
        return min(hamming_distance_hex(current[0], old) for old in stored)
    distances = [[hamming_distance_hex(q, old) for old in stored] for q in current]
    if any(min(row) > limit for row in distances):
        return limit + 1

    def assign(i: int, seen: set[int], threshold: int) -> bool:
        for j, distance in enumerate(distances[i]):
            if distance > threshold or j in seen:
                continue
            seen.add(j)
            if j not in owners or assign(owners[j], seen, threshold):
                owners[j] = i
                return True
        return False

    for threshold in sorted({d for row in distances for d in row if d <= limit}):
        owners: dict[int, int] = {}
        if all(assign(i, set(), threshold) for i in range(len(current))):
            return threshold
    return limit + 1


@dataclass(frozen=True)
class MarsEntry:
    """单条同群历史火星索引记录。"""

    entry_id: int
    session_id: str
    message_id: str
    sender_id: str
    sender_name: str
    timestamp: float
    summary_text: str
    urls: tuple[str, ...]
    image_hashes: tuple[str, ...]
    image_phashes: tuple[str, ...]
    image_categories: tuple[str, ...]
    embedding_dim: int = 0
    forward_fp: str = ""
    forward_nodes: tuple[str, ...] = ()


def _decode_str_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except Exception:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(x) for x in parsed if str(x))


def _row_to_entry(row: sqlite3.Row) -> MarsEntry:
    return MarsEntry(
        entry_id=int(row["id"]),
        session_id=str(row["session_id"]),
        message_id=str(row["message_id"]),
        sender_id=str(row["sender_id"] or ""),
        sender_name=str(row["sender_name"] or ""),
        timestamp=float(row["timestamp"] or 0.0),
        summary_text=str(row["summary_text"] or ""),
        urls=_decode_str_tuple(row["urls_json"]),
        image_hashes=_decode_str_tuple(row["image_hashes_json"]),
        image_phashes=_decode_str_tuple(row["image_phashes_json"]),
        image_categories=_decode_str_tuple(row["image_categories_json"]),
        embedding_dim=int(row["embedding_dim"] or 0),
        forward_fp=str(row["forward_fp"] or "") if "forward_fp" in row.keys() else "",
        forward_nodes=_decode_str_tuple(row["forward_nodes_json"]) if "forward_nodes_json" in row.keys() else (),
    )


def _passes_sender_filter(
    row_sender_id: str,
    row_ts: float,
    *,
    same_sender_id: str,
    same_sender_cutoff_ts: float,
) -> bool:
    if same_sender_id and same_sender_cutoff_ts > 0 and row_sender_id == same_sender_id:
        return row_ts <= same_sender_cutoff_ts
    return True


def _build_exclude_ids_clause(
    column: str,
    exclude_message_id: str = "",
    exclude_message_ids: Iterable[str] = (),
) -> tuple[str, tuple[str, ...]]:
    ids = list(dict.fromkeys(str(mid) for mid in (exclude_message_id, *exclude_message_ids) if str(mid or "")))
    if not ids:
        return "", ()
    if len(ids) == 1:
        return f"AND {column} != ?", (ids[0],)
    placeholders = ",".join("?" for _ in ids)
    return f"AND {column} NOT IN ({placeholders})", tuple(ids)


class MarsStore:
    """线程安全的轻量 SQLite 火星索引库（严守 session_id 隔离）。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._group_overrides_cache: Optional[dict[str, bool]] = None

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS mars_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                sender_id TEXT NOT NULL DEFAULT '',
                sender_name TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                summary_text TEXT NOT NULL DEFAULT '',
                urls_json TEXT NOT NULL DEFAULT '[]',
                image_hashes_json TEXT NOT NULL DEFAULT '[]',
                image_phashes_json TEXT NOT NULL DEFAULT '[]',
                image_categories_json TEXT NOT NULL DEFAULT '[]',
                embedding BLOB,
                embedding_dim INTEGER NOT NULL DEFAULT 0,
                protection_only INTEGER NOT NULL DEFAULT 0,
                forward_fp TEXT NOT NULL DEFAULT '',
                forward_nodes_json TEXT NOT NULL DEFAULT '[]',
                images_pending INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, message_id)
            );
            CREATE INDEX IF NOT EXISTS idx_mars_entries_session_ts
                ON mars_entries (session_id, timestamp);

            CREATE TABLE IF NOT EXISTS mars_url_index (
                session_id TEXT NOT NULL,
                norm_url TEXT NOT NULL,
                entry_id INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                PRIMARY KEY (session_id, norm_url, entry_id)
            );
            CREATE INDEX IF NOT EXISTS idx_mars_url_lookup
                ON mars_url_index (session_id, norm_url, timestamp);
            CREATE INDEX IF NOT EXISTS idx_mars_url_entry_id
                ON mars_url_index (entry_id);

            CREATE TABLE IF NOT EXISTS mars_hash_index (
                session_id TEXT NOT NULL,
                image_hash TEXT NOT NULL,
                entry_id INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                PRIMARY KEY (session_id, image_hash, entry_id)
            );
            CREATE INDEX IF NOT EXISTS idx_mars_hash_lookup
                ON mars_hash_index (session_id, image_hash, timestamp);
            CREATE INDEX IF NOT EXISTS idx_mars_hash_entry_id
                ON mars_hash_index (entry_id);

            CREATE TABLE IF NOT EXISTS mars_group_overrides (
                group_id TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mars_roasted_events (
                session_id TEXT NOT NULL,
                entry_id INTEGER NOT NULL,
                roasted_at REAL NOT NULL,
                PRIMARY KEY (session_id, entry_id)
            );
            CREATE INDEX IF NOT EXISTS idx_mars_roasted_events_at
                ON mars_roasted_events (roasted_at);
            """
        )
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(mars_entries)").fetchall()}
        if "protection_only" not in cols:
            conn.execute("ALTER TABLE mars_entries ADD COLUMN protection_only INTEGER NOT NULL DEFAULT 0")
        if "forward_fp" not in cols:
            conn.execute("ALTER TABLE mars_entries ADD COLUMN forward_fp TEXT NOT NULL DEFAULT ''")
        if "forward_nodes_json" not in cols:
            conn.execute("ALTER TABLE mars_entries ADD COLUMN forward_nodes_json TEXT NOT NULL DEFAULT '[]'")
        if "images_pending" not in cols:
            conn.execute("ALTER TABLE mars_entries ADD COLUMN images_pending INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_mars_entries_forward_fp ON mars_entries (session_id, forward_fp, timestamp)"
        )
        conn.commit()
        self._conn = conn
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self._group_overrides_cache = None

    def upsert_entry(
        self,
        *,
        session_id: str,
        message_id: str,
        sender_id: str,
        sender_name: str,
        timestamp: float,
        summary_text: str,
        urls: Sequence[str] = (),
        image_hashes: Sequence[str] = (),
        image_phashes: Sequence[str] = (),
        image_categories: Sequence[str] = (),
        embedding_blob: bytes | None = None,
        embedding_dim: int = 0,
        forward_fp: str = "",
        forward_nodes: Sequence[str] = (),
        images_pending: bool = False,
    ) -> int:
        clean_urls = list(dict.fromkeys(str(u) for u in urls if u))
        clean_hashes = list(dict.fromkeys(str(h).lower() for h in image_hashes if h))
        clean_phashes = list(dict.fromkeys(str(p).lower() for p in image_phashes if p))
        clean_cats = [str(c) for c in image_categories if c]
        clean_forward_fp = str(forward_fp or "").strip().lower()
        clean_forward_nodes = list(dict.fromkeys(str(n).strip().lower() for n in forward_nodes if str(n).strip()))

        with self._lock:
            conn = self._ensure_conn()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO mars_entries (
                        session_id, message_id, sender_id, sender_name, timestamp,
                        summary_text, urls_json, image_hashes_json, image_phashes_json,
                        image_categories_json, embedding, embedding_dim,
                        forward_fp, forward_nodes_json, images_pending
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, message_id) DO UPDATE SET
                        sender_id = excluded.sender_id,
                        sender_name = excluded.sender_name,
                        timestamp = excluded.timestamp,
                        summary_text = excluded.summary_text,
                        urls_json = excluded.urls_json,
                        image_hashes_json = excluded.image_hashes_json,
                        image_phashes_json = excluded.image_phashes_json,
                        image_categories_json = excluded.image_categories_json,
                        embedding = COALESCE(excluded.embedding, mars_entries.embedding),
                        embedding_dim = CASE WHEN excluded.embedding IS NOT NULL THEN excluded.embedding_dim ELSE mars_entries.embedding_dim END,
                        forward_fp = CASE WHEN excluded.forward_fp != '' THEN excluded.forward_fp ELSE mars_entries.forward_fp END,
                        forward_nodes_json = CASE WHEN excluded.forward_nodes_json != '[]' THEN excluded.forward_nodes_json ELSE mars_entries.forward_nodes_json END,
                        images_pending = excluded.images_pending
                    """,
                    (
                        session_id,
                        message_id,
                        sender_id,
                        sender_name,
                        float(timestamp),
                        summary_text,
                        json.dumps(clean_urls, ensure_ascii=False),
                        json.dumps(clean_hashes, ensure_ascii=False),
                        json.dumps(clean_phashes, ensure_ascii=False),
                        json.dumps(clean_cats, ensure_ascii=False),
                        embedding_blob,
                        int(embedding_dim) if embedding_blob else 0,
                        clean_forward_fp,
                        json.dumps(clean_forward_nodes, ensure_ascii=False),
                        1 if images_pending else 0,
                    ),
                )
                row = conn.execute(
                    "SELECT id FROM mars_entries WHERE session_id = ? AND message_id = ?",
                    (session_id, message_id),
                ).fetchone()
                entry_id = int(row["id"]) if row is not None else int(cur.lastrowid or 0)

                conn.execute("DELETE FROM mars_url_index WHERE entry_id = ?", (entry_id,))
                for u in clean_urls:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO mars_url_index (session_id, norm_url, entry_id, timestamp)
                        VALUES (?, ?, ?, ?)
                        """,
                        (session_id, u, entry_id, float(timestamp)),
                    )
                conn.execute("DELETE FROM mars_hash_index WHERE entry_id = ?", (entry_id,))
                for h in clean_hashes:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO mars_hash_index (session_id, image_hash, entry_id, timestamp)
                        VALUES (?, ?, ?, ?)
                        """,
                        (session_id, h, entry_id, float(timestamp)),
                    )
                conn.commit()
                return entry_id
            except Exception:
                conn.rollback()
                raise

    def find_by_urls(
        self,
        session_id: str,
        urls: Iterable[str],
        *,
        min_ts: float,
        max_ts: float,
        exclude_message_id: str = "",
        exclude_message_ids: Iterable[str] = (),
        same_sender_id: str = "",
        same_sender_cutoff_ts: float = 0.0,
    ) -> Optional[tuple[MarsEntry, str]]:
        norm_urls = [str(u) for u in urls if u]
        if not session_id or not norm_urls or max_ts < min_ts:
            return None
        placeholders = ",".join("?" for _ in norm_urls)
        excl_clause, excl_params = _build_exclude_ids_clause("e.message_id", exclude_message_id, exclude_message_ids)
        sender_clause = ""
        sender_params: tuple[Any, ...] = ()
        if same_sender_id and same_sender_cutoff_ts > 0:
            sender_clause = "AND NOT (e.sender_id = ? AND e.timestamp > ?)"
            sender_params = (same_sender_id, float(same_sender_cutoff_ts))
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                f"""
                SELECT e.*, u.norm_url AS matched_url
                FROM mars_url_index u
                JOIN mars_entries e ON e.id = u.entry_id
                WHERE u.session_id = ?
                  AND e.session_id = ?
                  AND e.protection_only = 0
                  AND u.norm_url IN ({placeholders})
                  AND u.timestamp >= ?
                  AND u.timestamp <= ?
                  {excl_clause}
                  {sender_clause}
                ORDER BY u.timestamp ASC
                LIMIT 1
                """,
                (
                    session_id,
                    session_id,
                    *norm_urls,
                    float(min_ts),
                    float(max_ts),
                    *excl_params,
                    *sender_params,
                ),
            ).fetchone()
        if row is None:
            return None
        return _row_to_entry(row), str(row["matched_url"])

    def find_by_image_hashes(
        self,
        session_id: str,
        image_hashes: Iterable[str],
        *,
        min_ts: float,
        max_ts: float,
        exclude_message_id: str = "",
        exclude_message_ids: Iterable[str] = (),
        same_sender_id: str = "",
        same_sender_cutoff_ts: float = 0.0,
        require_all: bool = False,
    ) -> Optional[tuple[MarsEntry, str]]:
        clean = list(dict.fromkeys(str(h).lower() for h in image_hashes if h))
        if not session_id or not clean or max_ts < min_ts:
            return None
        placeholders = ",".join("?" for _ in clean)
        excl_clause, excl_params = _build_exclude_ids_clause("e.message_id", exclude_message_id, exclude_message_ids)
        sender_clause = ""
        sender_params: tuple[Any, ...] = ()
        if same_sender_id and same_sender_cutoff_ts > 0:
            sender_clause = "AND NOT (e.sender_id = ? AND e.timestamp > ?)"
            sender_params = (same_sender_id, float(same_sender_cutoff_ts))
        with self._lock:
            conn = self._ensure_conn()
            if require_all and len(clean) > 1:
                row = conn.execute(
                    f"""
                    SELECT e.*, MIN(h.image_hash) AS matched_hash
                    FROM mars_hash_index h
                    JOIN mars_entries e ON e.id = h.entry_id
                    WHERE h.session_id = ?
                      AND e.session_id = ?
                      AND e.protection_only = 0
                      AND h.image_hash IN ({placeholders})
                      AND h.timestamp >= ?
                      AND h.timestamp <= ?
                      {excl_clause}
                      {sender_clause}
                    GROUP BY e.id
                    HAVING COUNT(DISTINCT h.image_hash) = ?
                    ORDER BY MIN(h.timestamp) ASC
                    LIMIT 1
                    """,
                    (
                        session_id,
                        session_id,
                        *clean,
                        float(min_ts),
                        float(max_ts),
                        *excl_params,
                        *sender_params,
                        len(clean),
                    ),
                ).fetchone()
            else:
                row = conn.execute(
                    f"""
                    SELECT e.*, h.image_hash AS matched_hash
                    FROM mars_hash_index h
                    JOIN mars_entries e ON e.id = h.entry_id
                    WHERE h.session_id = ?
                      AND e.session_id = ?
                      AND e.protection_only = 0
                      AND h.image_hash IN ({placeholders})
                      AND h.timestamp >= ?
                      AND h.timestamp <= ?
                      {excl_clause}
                      {sender_clause}
                    ORDER BY h.timestamp ASC
                    LIMIT 1
                    """,
                    (
                        session_id,
                        session_id,
                        *clean,
                        float(min_ts),
                        float(max_ts),
                        *excl_params,
                        *sender_params,
                    ),
                ).fetchone()
        if row is None:
            return None
        return _row_to_entry(row), str(row["matched_hash"])

    def find_by_phash(
        self,
        session_id: str,
        phashes: Sequence[str],
        *,
        max_distance: int,
        min_ts: float,
        max_ts: float,
        strict_distance: int = -1,
        strict_max_ts: Optional[float] = None,
        exclude_message_id: str = "",
        exclude_message_ids: Iterable[str] = (),
        same_sender_id: str = "",
        same_sender_cutoff_ts: float = 0.0,
    ) -> Optional[tuple[MarsEntry, int]]:
        clean = [str(p).lower() for p in phashes if p]
        if not session_id or not clean or max_distance < 0 or max_ts < min_ts:
            return None
        excl_clause, excl_params = _build_exclude_ids_clause("message_id", exclude_message_id, exclude_message_ids)
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                f"""
                SELECT id, sender_id, timestamp, image_phashes_json
                FROM mars_entries
                WHERE session_id = ?
                  AND protection_only = 0
                  AND timestamp >= ?
                  AND timestamp <= ?
                  {excl_clause}
                  AND image_phashes_json != '[]'
                ORDER BY timestamp ASC
                """,
                (session_id, float(min_ts), float(max_ts), *excl_params),
            ).fetchall()

        best_id: Optional[int] = None
        best_dist = max_distance + 1
        for row in rows:
            if not _passes_sender_filter(
                str(row["sender_id"] or ""),
                float(row["timestamp"] or 0.0),
                same_sender_id=same_sender_id,
                same_sender_cutoff_ts=same_sender_cutoff_ts,
            ):
                continue
            stored = _decode_str_tuple(row["image_phashes_json"])
            if not stored:
                continue
            local_min = _group_phash_distance(clean, stored, max_distance)
            # 选最近似候选前过滤，避免窗口内的同图遮住更早的有效记录。
            if local_min <= strict_distance and strict_max_ts is not None and row["timestamp"] > strict_max_ts:
                continue
            if local_min <= max_distance and local_min < best_dist:
                best_dist = local_min
                best_id = int(row["id"])
                if best_dist == 0:
                    break
        if best_id is None:
            return None
        with self._lock:
            conn = self._ensure_conn()
            full_row = conn.execute("SELECT * FROM mars_entries WHERE id = ?", (best_id,)).fetchone()
        if full_row is None:
            return None
        return _row_to_entry(full_row), best_dist

    def find_by_forward(
        self,
        session_id: str,
        forward_fp: str,
        node_hashes: Sequence[str] = (),
        *,
        min_ts: float,
        max_ts: float,
        exclude_message_id: str = "",
        exclude_message_ids: Iterable[str] = (),
        same_sender_id: str = "",
        same_sender_cutoff_ts: float = 0.0,
    ) -> Optional[tuple[MarsEntry, str, float]]:
        """查找同群历史上转发过的同一条/高度重合的合并聊天记录（先查精确指纹，再查节点集合重合度）。"""
        clean_fp = str(forward_fp or "").strip().lower()
        cur_nodes = {str(n).strip().lower() for n in node_hashes if str(n).strip()}
        if not session_id or (not clean_fp and not cur_nodes) or max_ts < min_ts:
            return None

        excl_clause, excl_params = _build_exclude_ids_clause("message_id", exclude_message_id, exclude_message_ids)
        sender_clause = ""
        sender_params: tuple[Any, ...] = ()
        if same_sender_id and same_sender_cutoff_ts > 0:
            sender_clause = "AND NOT (sender_id = ? AND timestamp > ?)"
            sender_params = (same_sender_id, float(same_sender_cutoff_ts))

        if clean_fp:
            with self._lock:
                conn = self._ensure_conn()
                row = conn.execute(
                    f"""
                    SELECT *
                    FROM mars_entries
                    WHERE session_id = ?
                      AND protection_only = 0
                      AND forward_fp = ?
                      AND timestamp >= ?
                      AND timestamp <= ?
                      {excl_clause}
                      {sender_clause}
                    ORDER BY timestamp ASC
                    LIMIT 1
                    """,
                    (
                        session_id,
                        clean_fp,
                        float(min_ts),
                        float(max_ts),
                        *excl_params,
                        *sender_params,
                    ),
                ).fetchone()
            if row is not None:
                return _row_to_entry(row), "forward_exact", 1.0

        if not cur_nodes:
            return None

        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                f"""
                SELECT id, sender_id, timestamp, forward_nodes_json
                FROM mars_entries
                WHERE session_id = ?
                  AND protection_only = 0
                  AND forward_nodes_json != '[]'
                  AND timestamp >= ?
                  AND timestamp <= ?
                  {excl_clause}
                ORDER BY timestamp ASC
                """,
                (session_id, float(min_ts), float(max_ts), *excl_params),
            ).fetchall()

        best_id: Optional[int] = None
        best_ratio = 0.0
        for row in rows:
            if not _passes_sender_filter(
                str(row["sender_id"] or ""),
                float(row["timestamp"] or 0.0),
                same_sender_id=same_sender_id,
                same_sender_cutoff_ts=same_sender_cutoff_ts,
            ):
                continue
            stored_nodes = set(_decode_str_tuple(row["forward_nodes_json"]))
            if not stored_nodes:
                continue
            shared_nodes = cur_nodes & stored_nodes
            shared = len(shared_nodes)
            if shared <= 0:
                continue
            denom = min(len(cur_nodes), len(stored_nodes))
            ratio = shared / float(denom)
            has_long_shared = any(n.startswith("l:") for n in shared_nodes)
            is_match = (
                (shared >= 2 and ratio >= 0.60)
                or (shared == 1 and len(cur_nodes) == 1 and len(stored_nodes) == 1)
                or (has_long_shared and (ratio >= 0.50 or len(cur_nodes) <= 2))
            )
            if is_match and ratio > best_ratio:
                best_ratio = ratio
                best_id = int(row["id"])
                if best_ratio >= 1.0:
                    break

        if best_id is None:
            return None
        with self._lock:
            conn = self._ensure_conn()
            full_row = conn.execute("SELECT * FROM mars_entries WHERE id = ?", (best_id,)).fetchone()
        if full_row is None:
            return None
        return _row_to_entry(full_row), "forward_overlap", best_ratio

    def recent_summaries(self, sid: str, start: float, end: float, mid: str) -> list[str]:
        """补足活跃群中已超出宿主最近消息条数的资讯，只取已有摘要。"""
        return [summary for _, summary in self.recent_dated_summaries(sid, start, end, mid)]

    def recent_dated_summaries(self, sid: str, start: float, end: float, mid: str) -> list[tuple[float, str]]:
        """返回同群滚动窗口内的 (timestamp, summary_text) 列表，用于计算剩余 24h 跟问冷却时间。"""
        with self._lock:
            rows = self._ensure_conn().execute(
                "SELECT timestamp, summary_text FROM mars_entries WHERE session_id=? AND protection_only=0 "
                "AND timestamp>? AND timestamp<=? AND message_id<>? AND summary_text<>'' ORDER BY timestamp",
                (sid, start, end, mid),
            )
            return [(float(row[0]), str(row[1])) for row in rows]

    def has_recent_vectors(self, sid: str, start: float, end: float, mid: str) -> bool:
        """检查同群指定滚动窗口内是否存在带向量的近期事件记录。"""
        if not sid or end < start:
            return False
        with self._lock:
            row = self._ensure_conn().execute(
                "SELECT 1 FROM mars_entries WHERE session_id=? AND protection_only=0 AND timestamp>=? AND timestamp<=? "
                "AND message_id<>? AND embedding IS NOT NULL AND embedding_dim>0 LIMIT 1",
                (sid, float(start), float(end), mid),
            ).fetchone()
            return row is not None

    def _offline_archive(self) -> sqlite3.Connection:
        """只供旧版离线导入工具显式调用。群聊运行时不建表、不读写归档。"""
        conn = self._ensure_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS mars_news (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, group_id TEXT NOT NULL,
                message_id TEXT NOT NULL, sender_id TEXT, sender_name TEXT, timestamp REAL NOT NULL,
                summary_text TEXT NOT NULL, urls_json TEXT, image_hashes_json TEXT, image_phashes_json TEXT,
                image_categories_json TEXT, embedding BLOB, embedding_dim INTEGER NOT NULL,
                fingerprint TEXT NOT NULL, work TEXT, season TEXT, event_type TEXT NOT NULL,
                confidence REAL NOT NULL, model TEXT NOT NULL,
                UNIQUE(session_id, message_id), UNIQUE(session_id, fingerprint)
            );
            CREATE INDEX IF NOT EXISTS idx_news_time ON mars_news(session_id,timestamp);
        """)
        return conn

    def count_news(self, sid: str) -> int:
        with self._lock:
            return self._offline_archive().execute(
                "SELECT COUNT(*) FROM mars_news WHERE session_id=?", (sid,)).fetchone()[0]

    def known_news(self, sid: str, key: str) -> bool:
        with self._lock:
            return self._offline_archive().execute(
                "SELECT 1 FROM mars_news WHERE session_id=? AND fingerprint=?", (sid, key)).fetchone() is not None

    def save_news(self, entry: MarsEntry, label: str, confidence: float, blob: bytes | None,
                  *, group_id: str = "", model: str = "embedding") -> bool:
        text = entry.summary_text
        key = fingerprint(text)
        with self._lock:
            conn = self._offline_archive()
            with conn:
                cursor = conn.execute("""
                    INSERT INTO mars_news(session_id, group_id, message_id, sender_id, sender_name,
                        timestamp, summary_text, urls_json, image_hashes_json, image_phashes_json,
                        image_categories_json, embedding, embedding_dim, fingerprint, work, season,
                        event_type, confidence, model)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(session_id,fingerprint) DO UPDATE SET
                        group_id=CASE WHEN excluded.group_id != '' THEN excluded.group_id ELSE mars_news.group_id END,
                        timestamp=excluded.timestamp, message_id=excluded.message_id,
                        sender_id=excluded.sender_id, sender_name=excluded.sender_name,
                        urls_json=excluded.urls_json, image_hashes_json=excluded.image_hashes_json,
                        image_phashes_json=excluded.image_phashes_json, image_categories_json=excluded.image_categories_json
                    WHERE excluded.timestamp < mars_news.timestamp
                    ON CONFLICT(session_id,message_id) DO NOTHING
                """, (entry.session_id, group_id, entry.message_id, entry.sender_id, entry.sender_name,
                      entry.timestamp, text, json.dumps(entry.urls), json.dumps(entry.image_hashes),
                      json.dumps(entry.image_phashes), json.dumps(entry.image_categories),
                      blob, len(blob)//4 if blob else 0, key, "", "", label, confidence, model))
                return bool(cursor.rowcount)

    def find_by_vector(
        self,
        session_id: str,
        query_blob: bytes,
        *,
        query_dim: int,
        threshold: float,
        top_k: int,
        min_ts: float,
        max_ts: float,
        exclude_message_id: str = "",
        exclude_message_ids: Iterable[str] = (),
        same_sender_id: str = "",
        same_sender_cutoff_ts: float = 0.0,
    ) -> list[tuple[MarsEntry, float]]:
        if not session_id or not query_blob or query_dim <= 0 or max_ts < min_ts:
            return []
        excl_clause, excl_params = _build_exclude_ids_clause("message_id", exclude_message_id, exclude_message_ids)
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                f"""
                SELECT id, sender_id, timestamp, embedding
                FROM mars_entries
                WHERE session_id = ?
                  AND protection_only = 0
                  AND timestamp >= ?
                  AND timestamp <= ?
                  {excl_clause}
                  AND embedding IS NOT NULL
                  AND embedding_dim = ?
                ORDER BY timestamp DESC
                """,
                (session_id, float(min_ts), float(max_ts), *excl_params, int(query_dim)),
            ).fetchall()

        if not rows:
            return []

        eligible_rows: list[sqlite3.Row] = []
        for row in rows:
            if _passes_sender_filter(
                str(row["sender_id"] or ""),
                float(row["timestamp"] or 0.0),
                same_sender_id=same_sender_id,
                same_sender_cutoff_ts=same_sender_cutoff_ts,
            ):
                eligible_rows.append(row)
        if not eligible_rows:
            return []

        scored_ids: list[tuple[int, float, float]] = []
        if _np is not None:
            q_vec = _np.frombuffer(query_blob, dtype=_np.float32)
            valid_rows: list[sqlite3.Row] = []
            blobs: list[bytes] = []
            expected_bytes = query_dim * 4
            for row in eligible_rows:
                blob = row["embedding"]
                if isinstance(blob, (bytes, bytearray, memoryview)) and len(blob) == expected_bytes:
                    valid_rows.append(row)
                    blobs.append(bytes(blob))
            if valid_rows:
                mat = _np.frombuffer(b"".join(blobs), dtype=_np.float32).reshape(len(valid_rows), query_dim)
                sims = mat @ q_vec
                for row, sim in zip(valid_rows, sims.tolist()):
                    if sim >= threshold:
                        scored_ids.append((int(row["id"]), float(sim), float(row["timestamp"] or 0.0)))
        else:
            q_arr = unpack_vector(query_blob)
            for row in eligible_rows:
                blob = row["embedding"]
                if not blob:
                    continue
                sim = dot_normalized(q_arr, unpack_vector(bytes(blob)))
                if sim >= threshold:
                    scored_ids.append((int(row["id"]), float(sim), float(row["timestamp"] or 0.0)))

        if not scored_ids:
            return []

        # 相似度高者优先，同相似度取更早发过的原消息
        scored_ids.sort(key=lambda item: (-item[1], item[2]))
        selected = scored_ids[: max(1, int(top_k))]
        target_ids = [item[0] for item in selected]
        placeholders = ",".join("?" for _ in target_ids)
        with self._lock:
            conn = self._ensure_conn()
            hydrated = conn.execute(
                f"SELECT * FROM mars_entries WHERE id IN ({placeholders})",
                target_ids,
            ).fetchall()
        entry_by_id = {int(r["id"]): _row_to_entry(r) for r in hydrated}
        result: list[tuple[MarsEntry, float]] = []
        for entry_id, sim, _ in selected:
            entry = entry_by_id.get(entry_id)
            if entry is not None:
                result.append((entry, sim))
        return result

    def find_pending_image_entries(
        self,
        session_id: str,
        *,
        min_ts: float,
        limit: int = 8,
        exclude_entry_ids: Sequence[int] = (),
    ) -> list[MarsEntry]:
        if not session_id or limit <= 0:
            return []
        clean_exclude = [int(eid) for eid in exclude_entry_ids if int(eid) > 0][:500]
        exclude_clause = ""
        params: list[Any] = [session_id, float(min_ts)]
        if clean_exclude:
            placeholders = ",".join("?" for _ in clean_exclude)
            exclude_clause = f"AND id NOT IN ({placeholders})"
            params.extend(clean_exclude)
        params.append(int(limit))
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                f"""
                SELECT *
                FROM mars_entries
                WHERE session_id = ?
                  AND protection_only = 0
                  AND timestamp >= ?
                  AND image_hashes_json != '[]'
                  AND (images_pending = 1 OR embedding IS NULL)
                  {exclude_clause}
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [_row_to_entry(r) for r in rows]

    def update_entry_enrichment(
        self,
        entry_id: int,
        *,
        session_id: str,
        timestamp: float,
        summary_text: str,
        urls: Sequence[str] = (),
        image_categories: Sequence[str] = (),
        embedding_blob: bytes | None = None,
        embedding_dim: int = 0,
        images_pending: Optional[bool] = None,
    ) -> bool:
        clean_urls = list(dict.fromkeys(str(u) for u in urls if u))
        clean_cats = [str(c) for c in image_categories if c]
        with self._lock:
            conn = self._ensure_conn()
            try:
                existing = conn.execute(
                    "SELECT urls_json, image_categories_json, protection_only, images_pending FROM mars_entries WHERE id = ? AND session_id = ?",
                    (int(entry_id), session_id),
                ).fetchone()
                if existing is None:
                    return False
                is_prot_only = bool(int(existing["protection_only"] or 0))
                next_pending = int(existing["images_pending"] or 0) if images_pending is None else (1 if images_pending else 0)
                merged_urls = list(dict.fromkeys([*_decode_str_tuple(existing["urls_json"]), *clean_urls]))
                merged_cats = clean_cats or list(_decode_str_tuple(existing["image_categories_json"]))
                conn.execute(
                    """
                    UPDATE mars_entries
                    SET summary_text = CASE WHEN ? != '' THEN ? ELSE summary_text END,
                        urls_json = ?,
                        image_categories_json = ?,
                        embedding = COALESCE(?, embedding),
                        embedding_dim = CASE WHEN ? IS NOT NULL THEN ? ELSE embedding_dim END,
                        images_pending = ?
                    WHERE id = ? AND session_id = ?
                    """,
                    (
                        summary_text,
                        summary_text,
                        json.dumps(merged_urls, ensure_ascii=False),
                        json.dumps(merged_cats, ensure_ascii=False),
                        embedding_blob,
                        embedding_blob,
                        int(embedding_dim) if embedding_blob else 0,
                        next_pending,
                        int(entry_id),
                        session_id,
                    ),
                )
                if not is_prot_only:
                    for u in clean_urls:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO mars_url_index (session_id, norm_url, entry_id, timestamp)
                            VALUES (?, ?, ?, ?)
                            """,
                            (session_id, u, int(entry_id), float(timestamp)),
                        )
                conn.commit()
                return True
            except Exception:
                conn.rollback()
                raise

    def clear_images_pending(self, entry_id: int, session_id: str) -> None:
        with self._lock:
            conn = self._ensure_conn()
            try:
                conn.execute(
                    "UPDATE mars_entries SET images_pending = 0 WHERE id = ? AND session_id = ?",
                    (int(entry_id), session_id),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def prune_session(
        self,
        session_id: str,
        *,
        max_age_seconds: float,
        max_records: int,
        now: float | None = None,
    ) -> int:
        current = time.time() if now is None else float(now)
        cutoff = current - max(60.0, float(max_age_seconds))
        limit = max(50, int(max_records))
        with self._lock:
            conn = self._ensure_conn()
            try:
                expired_ids = [
                    int(r["id"])
                    for r in conn.execute(
                        "SELECT id FROM mars_entries WHERE session_id = ? AND timestamp < ?",
                        (session_id, cutoff),
                    ).fetchall()
                ]
                overflow_ids = [
                    int(r["id"])
                    for r in conn.execute(
                        """
                        SELECT id FROM mars_entries
                        WHERE session_id = ?
                        ORDER BY timestamp DESC, id DESC
                        LIMIT -1 OFFSET ?
                        """,
                        (session_id, limit),
                    ).fetchall()
                ]
                to_delete = list(dict.fromkeys([*expired_ids, *overflow_ids]))
                if not to_delete:
                    return 0
                batch_size = 500
                for start in range(0, len(to_delete), batch_size):
                    chunk = to_delete[start : start + batch_size]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(f"DELETE FROM mars_url_index WHERE entry_id IN ({placeholders})", chunk)
                    conn.execute(f"DELETE FROM mars_hash_index WHERE entry_id IN ({placeholders})", chunk)
                    conn.execute(
                        f"DELETE FROM mars_roasted_events WHERE session_id = ? AND entry_id IN ({placeholders})",
                        [session_id, *chunk],
                    )
                    conn.execute(f"DELETE FROM mars_entries WHERE id IN ({placeholders})", chunk)
                conn.commit()
                return len(to_delete)
            except Exception:
                conn.rollback()
                raise

    def count_entries(self, session_id: str = "") -> int:
        with self._lock:
            conn = self._ensure_conn()
            if session_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM mars_entries WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM mars_entries").fetchone()
            return int(row["c"]) if row is not None else 0

    def preload_group_overrides(self) -> dict[str, bool]:
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute("SELECT group_id, enabled FROM mars_group_overrides").fetchall()
            loaded = {str(r["group_id"]): bool(int(r["enabled"])) for r in rows}
            self._group_overrides_cache = loaded
            return dict(loaded)

    def set_group_override(self, group_id: str, enabled: bool) -> None:
        gid = str(group_id or "").strip()
        if not gid:
            return
        with self._lock:
            conn = self._ensure_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO mars_group_overrides (group_id, enabled, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(group_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        updated_at = excluded.updated_at
                    """,
                    (gid, 1 if enabled else 0, time.time()),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            if self._group_overrides_cache is not None:
                self._group_overrides_cache[gid] = bool(enabled)

    def get_group_override(self, group_id: str) -> Optional[bool]:
        gid = str(group_id or "").strip()
        if not gid:
            return None
        cached = self._group_overrides_cache
        if cached is not None:
            return cached.get(gid)
        return self.preload_group_overrides().get(gid)

    def list_group_overrides(self) -> dict[str, bool]:
        cached = self._group_overrides_cache
        if cached is not None:
            return dict(cached)
        return self.preload_group_overrides()

    def load_roasted_events(self, limit: int = 4096) -> list[tuple[str, int, float]]:
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                """
                SELECT session_id, entry_id, roasted_at
                FROM (
                    SELECT session_id, entry_id, roasted_at
                    FROM mars_roasted_events
                    ORDER BY roasted_at DESC
                    LIMIT ?
                )
                ORDER BY roasted_at ASC
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [(str(r["session_id"]), int(r["entry_id"]), float(r["roasted_at"])) for r in rows]

    def get_roasted_event_ts(self, session_id: str, entry_id: int) -> float:
        sid = str(session_id or "").strip()
        eid = int(entry_id or 0)
        if not sid or eid <= 0:
            return 0.0
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT roasted_at FROM mars_roasted_events WHERE session_id = ? AND entry_id = ?",
                (sid, eid),
            ).fetchone()
        return float(row["roasted_at"]) if row is not None else 0.0

    def record_roasted_event(self, session_id: str, entry_id: int, roasted_at: float) -> None:
        sid = str(session_id or "").strip()
        eid = int(entry_id or 0)
        if not sid or eid <= 0:
            return
        with self._lock:
            conn = self._ensure_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO mars_roasted_events (session_id, entry_id, roasted_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id, entry_id) DO UPDATE SET
                        roasted_at = excluded.roasted_at
                    """,
                    (sid, eid, float(roasted_at)),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
