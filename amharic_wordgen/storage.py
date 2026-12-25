"""SQLite and PostgreSQL persistence for corpus evidence and verification decisions."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterable, Iterator, Mapping



def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_storage_full(error: BaseException | str) -> bool:
    """Recognize database capacity errors across SQLite and PostgreSQL."""
    detail = f"{type(error).__name__}: {error}".casefold()
    return any(text in detail for text in (
        "diskfull", "disk full", "database or disk is full", "project size limit",
        "could not extend file", "no space left on device",
    ))


def json_text(value: Any) -> str:
    def safe(item: Any) -> Any:
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, Mapping):
            return {str(key): safe(part) for key, part in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(part) for part in item]
        return item

    return json.dumps(
        safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


SCHEMA = """
CREATE TABLE IF NOT EXISTS store_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    document_id INTEGER PRIMARY KEY,
    source_uri TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    media_type TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    UNIQUE(source_uri, sha256)
);
CREATE TABLE IF NOT EXISTS document_texts (
    document_id INTEGER PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
    source_sha256 TEXT NOT NULL,
    cleaned_text TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK(token_count >= 0),
    distinct_token_count INTEGER NOT NULL CHECK(distinct_token_count >= 0),
    normalization_profile TEXT NOT NULL,
    saved_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lexicon_entries (
    canonical_key TEXT PRIMARY KEY,
    surface_form TEXT NOT NULL,
    frequency INTEGER NOT NULL CHECK(frequency >= 0),
    document_count INTEGER NOT NULL CHECK(document_count >= 0),
    first_seen_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lexicon_observations (
    document_id INTEGER NOT NULL REFERENCES documents(document_id),
    canonical_key TEXT NOT NULL REFERENCES lexicon_entries(canonical_key),
    observed_surface TEXT NOT NULL,
    frequency INTEGER NOT NULL CHECK(frequency > 0),
    PRIMARY KEY(document_id, canonical_key, observed_surface)
);
CREATE TABLE IF NOT EXISTS morph_candidates (
    canonical_key TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    analyses_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY(canonical_key, analyzer_id)
);
CREATE TABLE IF NOT EXISTS learned_models (
    model_id TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    normalization_profile TEXT NOT NULL,
    trained_at_utc TEXT NOT NULL,
    document_count INTEGER NOT NULL CHECK(document_count >= 0),
    token_count INTEGER NOT NULL CHECK(token_count >= 0),
    lexicon_size INTEGER NOT NULL CHECK(lexicon_size >= 0),
    content_sha256 TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    model_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS learned_morphemes (
    model_id TEXT NOT NULL REFERENCES learned_models(model_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('prefix_hypothesis', 'suffix_hypothesis')),
    form TEXT NOT NULL,
    supporting_stem_types INTEGER NOT NULL CHECK(supporting_stem_types >= 0),
    token_support INTEGER NOT NULL CHECK(token_support >= 0),
    productivity REAL NOT NULL CHECK(productivity >= 0.0),
    examples_json TEXT NOT NULL,
    PRIMARY KEY(model_id, kind, form)
);
CREATE TABLE IF NOT EXISTS crawl_runs (
    run_id TEXT PRIMARY KEY,
    state TEXT NOT NULL CHECK(state IN ('running', 'paused', 'stopping', 'stopped', 'complete', 'error')),
    config_json TEXT NOT NULL,
    processed_pages INTEGER NOT NULL DEFAULT 0 CHECK(processed_pages >= 0),
    started_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    finished_at_utc TEXT,
    error_message TEXT
);
CREATE TABLE IF NOT EXISTS crawl_frontier (
    url_hash TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES crawl_runs(run_id),
    canonical_url TEXT NOT NULL UNIQUE,
    domain TEXT NOT NULL,
    depth INTEGER NOT NULL CHECK(depth >= 0),
    priority REAL NOT NULL DEFAULT 0,
    anchor_text TEXT NOT NULL DEFAULT '',
    discovered_from TEXT,
    status TEXT NOT NULL CHECK(status IN ('queued', 'fetching', 'fetched', 'rejected', 'failed', 'skipped')),
    retries INTEGER NOT NULL DEFAULT 0 CHECK(retries >= 0),
    created_at_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_crawl_frontier_queue
    ON crawl_frontier(status, priority DESC, depth, created_at_utc);
CREATE INDEX IF NOT EXISTS idx_crawl_frontier_domain
    ON crawl_frontier(domain, status);
CREATE TABLE IF NOT EXISTS pages (
    url_hash TEXT PRIMARY KEY REFERENCES crawl_frontier(url_hash),
    run_id TEXT NOT NULL REFERENCES crawl_runs(run_id),
    canonical_url TEXT NOT NULL,
    fetched_at_utc TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    content_type TEXT NOT NULL,
    content_hash TEXT,
    lang_score REAL NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    text_chars INTEGER NOT NULL DEFAULT 0,
    token_count INTEGER NOT NULL DEFAULT 0,
    distinct_token_count INTEGER NOT NULL DEFAULT 0,
    accepted INTEGER NOT NULL DEFAULT 0 CHECK(accepted IN (0, 1)),
    rejection_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_pages_accepted ON pages(accepted, fetched_at_utc);
CREATE TABLE IF NOT EXISTS quarantine_tokens (
    token_key TEXT NOT NULL,
    surface_form TEXT NOT NULL,
    source_url TEXT NOT NULL,
    reason TEXT NOT NULL,
    observed_at_utc TEXT NOT NULL,
    PRIMARY KEY(token_key, source_url, reason)
);
CREATE INDEX IF NOT EXISTS idx_quarantine_reason ON quarantine_tokens(reason, observed_at_utc);
CREATE TABLE IF NOT EXISTS verified_words (
    canonical_key TEXT PRIMARY KEY,
    surface_form TEXT NOT NULL,
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    match_type TEXT NOT NULL,
    decision_id INTEGER,
    provenance_json TEXT NOT NULL,
    verified_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS filter_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_key TEXT NOT NULL,
    surface_form TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('accept', 'review', 'reject')),
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    reason TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_filter_decisions_key ON filter_decisions(canonical_key);
CREATE TABLE IF NOT EXISTS telegram_sources (
    chat_id TEXT PRIMARY KEY,
    chat_type TEXT NOT NULL,
    username TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 0 CHECK(enabled IN (0, 1)),
    discovered_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS telegram_messages (
    event_key TEXT PRIMARY KEY,
    update_id TEXT NOT NULL DEFAULT '',
    chat_id TEXT NOT NULL REFERENCES telegram_sources(chat_id),
    message_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    posted_at_utc TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK(token_count >= 0),
    UNIQUE(chat_id, message_id, content_sha256)
);
CREATE INDEX IF NOT EXISTS idx_telegram_messages_chat
    ON telegram_messages(chat_id, ingested_at_utc);

"""


class _HybridRow(dict[str, Any]):
    """A row supporting both SQLite-style numeric and mapping access."""

    def __init__(self, names: list[str], values: tuple[Any, ...]) -> None:
        super().__init__(zip(names, values))
        self._values = values

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


def _postgres_row_factory(cursor: Any) -> Any:
    # psycopg invokes the configured row factory for statements that do not
    # return rows (DDL and INSERT/UPDATE without RETURNING). Their cursors have
    # no description, so provide an empty mapping factory instead of iterating
    # over None during application startup.
    names = [column.name for column in cursor.description] if cursor.description else []
    return lambda values: _HybridRow(names, values)


class _PostgresConnection:
    """Small psycopg adapter that keeps the store's SQLite-shaped call sites."""

    def __init__(self, raw: Any, dsn: str) -> None:
        self.raw = raw
        self._dsn = dsn
        self._closed = False

    @staticmethod
    def _open_raw(dsn: str) -> Any:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - depends on deployment extras
            raise RuntimeError(
                "PostgreSQL storage requires psycopg; install the [postgres] extra"
            ) from exc
        return psycopg.connect(dsn, autocommit=True, row_factory=_postgres_row_factory)

    @classmethod
    def connect(cls, dsn: str) -> "_PostgresConnection":
        return cls(cls._open_raw(dsn), dsn)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PostgreSQL connection has been closed")
        if self.raw.closed:
            self.raw = self._open_raw(self._dsn)

    @staticmethod
    def _translate(sql: str) -> str:
        sql = re.sub(
            r"\bmax\(\s*([^,()]+),\s*([^()]+?)\s*\)",
            r"GREATEST(\1, \2)",
            sql,
            flags=re.IGNORECASE,
        )
        sql = re.sub(
            r"\bmin\(\s*([^,()]+),\s*([^()]+?)\s*\)",
            r"LEAST(\1, \2)",
            sql,
            flags=re.IGNORECASE,
        )
        return sql.replace("?", "%s")

    def execute(self, sql: str, params: Iterable[Any] = ()) -> Any:
        translated = self._translate(sql)
        values = tuple(params)
        self._ensure_open()
        try:
            return self.raw.execute(translated, values)
        except Exception as exc:
            # A serverless pooler can expire an idle client connection. If
            # psycopg already marked it closed before sending this statement,
            # reconnect and retry it once. Other execution failures propagate.
            if "connection is closed" not in str(exc).lower() or not self.raw.closed:
                raise
            self._ensure_open()
            return self.raw.execute(translated, values)

    def executemany(self, sql: str, params: Iterable[Iterable[Any]]) -> Any:
        self._ensure_open()
        return self.raw.executemany(self._translate(sql), params)

    def executescript(self, script: str) -> None:
        for statement in script.split(";"):
            if statement.strip():
                self.execute(statement)

    def commit(self) -> None:
        self.execute("COMMIT")

    def rollback(self) -> None:
        self.execute("ROLLBACK")

    def close(self) -> None:
        self._closed = True
        self.raw.close()


class CandidateStore:
    """A single-process SQLite or PostgreSQL store with serialized write transactions."""

    def __init__(self, path: str = "amharic.sqlite") -> None:
        self.path = path
        self._backend = "postgres" if path.startswith(("postgres://", "postgresql://")) else "sqlite"
        if self._backend == "sqlite" and path != ":memory:":
            Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if self._backend == "postgres":
            dsn = "postgresql://" + path[len("postgres://"):] if path.startswith("postgres://") else path
            self._conn = _PostgresConnection.connect(dsn)
            pg_schema = SCHEMA.replace(
                "document_id INTEGER PRIMARY KEY,", "document_id BIGSERIAL PRIMARY KEY,"
            ).replace(
                "decision_id INTEGER PRIMARY KEY AUTOINCREMENT,",
                "decision_id BIGSERIAL PRIMARY KEY,",
            )
            try:
                self._conn.executescript(pg_schema)
            except Exception as exc:
                if not is_storage_full(exc):
                    raise
                # An existing full database can still serve the dashboard.
                # Fail startup if the required schema has never been created.
                for table in ("store_settings", "crawl_runs", "crawl_frontier", "pages",
                              "documents", "document_texts", "lexicon_entries", "learned_models"):
                    self._conn.execute(f"SELECT 1 FROM {table} LIMIT 0")
        else:
            self._conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=30000")
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(SCHEMA)
            self._ensure_column("crawl_runs", "processed_pages", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("crawl_frontier", "run_id", "TEXT REFERENCES crawl_runs(run_id)")
            self._ensure_column("pages", "run_id", "TEXT REFERENCES crawl_runs(run_id)")
            self._conn.commit()

    def _ensure_column(self, table: str, column: str, declaration: str) -> None:
        present = {
            str(row[1]) for row in self._conn.execute(f"PRAGMA table_info({table})")
        }
        if column not in present:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def ping(self) -> None:
        """Check database reachability, reopening an expired Neon connection."""
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()

    def __enter__(self) -> "CandidateStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        with self._lock:
            self._conn.execute("BEGIN" if self._backend == "postgres" else "BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def document_exists(self, source_uri: str, sha256: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM documents WHERE source_uri=? AND sha256=?",
                (source_uri, sha256),
            ).fetchone()
            return row is not None

    def bind_normalization_profile(self, profile_id: str) -> None:
        """Bind one database to one canonical key policy to prevent accidental key collapse."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT setting_value FROM store_settings WHERE setting_key='normalization_profile'"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO store_settings(setting_key, setting_value) VALUES (?, ?)",
                    ("normalization_profile", profile_id),
                )
            elif str(row["setting_value"]) != profile_id:
                raise ValueError(
                    "database is bound to a different normalization profile; use a separate "
                    "database or perform an explicit migration"
                )

    def ingest_document(
        self,
        source_uri: str,
        sha256: str,
        media_type: str,
        metadata: Mapping[str, Any],
        token_counts: Mapping[str, tuple[str, int]],
        cleaned_text: str | None = None,
        token_count: int = 0,
        normalization_profile: str = "",
    ) -> bool:
        """Insert document and all token evidence in one transaction.

        token_counts maps canonical key to (first observed surface, frequency).
        Returns False for an already ingested source/checksum pair.
        """
        now = utc_now()
        with self.transaction() as conn:
            cur = conn.execute(
                """INSERT INTO documents
                   (source_uri, sha256, media_type, ingested_at_utc, metadata_json)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(source_uri, sha256) DO NOTHING
                   RETURNING document_id""",
                (source_uri, sha256, media_type, now, json_text(metadata)),
            )
            inserted = cur.fetchone()
            if inserted is None:
                return False
            document_id = int(inserted[0])
            if cleaned_text is not None:
                conn.execute(
                    """INSERT INTO document_texts
                       (document_id, source_sha256, cleaned_text, token_count,
                        distinct_token_count, normalization_profile, saved_at_utc)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (document_id, sha256, cleaned_text, token_count, len(token_counts),
                     normalization_profile, now),
                )
            for canonical_key, (surface, frequency) in token_counts.items():
                conn.execute(
                    """INSERT INTO lexicon_entries
                       (canonical_key, surface_form, frequency, document_count,
                        first_seen_utc, last_seen_utc)
                       VALUES (?, ?, ?, 1, ?, ?)
                       ON CONFLICT(canonical_key) DO UPDATE SET
                         frequency=lexicon_entries.frequency+excluded.frequency,
                         document_count=lexicon_entries.document_count+1,
                         last_seen_utc=excluded.last_seen_utc""",
                    (canonical_key, surface, frequency, now, now),
                )
                conn.execute(
                    """INSERT INTO lexicon_observations
                       (document_id, canonical_key, observed_surface, frequency)
                       VALUES (?, ?, ?, ?)""",
                    (document_id, canonical_key, surface, frequency),
                )
            return True

    def discover_telegram_source(
        self, chat_id: str, username: str, title: str, chat_type: str
    ) -> dict[str, Any]:
        """Remember an authorized bot chat without enabling collection by default."""
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO telegram_sources
                   (chat_id, chat_type, username, title, enabled, discovered_at_utc, updated_at_utc)
                   VALUES (?, ?, ?, ?, 0, ?, ?)
                   ON CONFLICT(chat_id) DO UPDATE SET
                     chat_type=excluded.chat_type,
                     username=CASE WHEN excluded.username <> '' THEN excluded.username ELSE telegram_sources.username END,
                     title=CASE WHEN excluded.title <> '' THEN excluded.title ELSE telegram_sources.title END,
                     updated_at_utc=excluded.updated_at_utc""",
                (str(chat_id), str(chat_type), str(username)[:256], str(title)[:300], now, now),
            )
            row = conn.execute(
                "SELECT chat_id, chat_type, username, title, enabled FROM telegram_sources WHERE chat_id=?",
                (str(chat_id),),
            ).fetchone()
        result = dict(row)
        result["enabled"] = bool(result["enabled"])
        return result

    def set_telegram_source_enabled(self, chat_id: str, enabled: bool) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE telegram_sources SET enabled=?, updated_at_utc=? WHERE chat_id=?",
                (1 if enabled else 0, utc_now(), str(chat_id)),
            )
            return cur.rowcount > 0

    def list_telegram_sources(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT s.chat_id, s.chat_type, s.username, s.title, s.enabled,
                          s.updated_at_utc,
                          s.discovered_at_utc, COUNT(m.event_key) AS message_count,
                          COALESCE(SUM(m.token_count), 0) AS token_count,
                          MAX(m.ingested_at_utc) AS last_message_at_utc
                   FROM telegram_sources s
                   LEFT JOIN telegram_messages m ON m.chat_id=s.chat_id
                   GROUP BY s.chat_id, s.chat_type, s.username, s.title,
                            s.enabled, s.discovered_at_utc, s.updated_at_utc
                   ORDER BY s.updated_at_utc DESC LIMIT ?""",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
            result = [dict(row) for row in rows]
        for row in result:
            row["enabled"] = bool(row["enabled"])
        return result

    def telegram_message_seen(self, event_key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM telegram_messages WHERE event_key=?", (event_key,)
            ).fetchone()
        return row is not None

    def record_telegram_message(
        self, *, event_key: str, update_id: str, chat_id: str, message_id: str,
        content_sha256: str, posted_at_utc: str, token_count: int,
    ) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                """INSERT INTO telegram_messages
                   (event_key, update_id, chat_id, message_id, content_sha256,
                    posted_at_utc, ingested_at_utc, token_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(event_key) DO NOTHING""",
                (event_key, update_id, str(chat_id), str(message_id), content_sha256,
                 posted_at_utc, utc_now(), int(token_count)),
            )
            return cur.rowcount > 0

    def telegram_stats(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                """SELECT COUNT(*) AS messages, COALESCE(SUM(token_count), 0) AS tokens,
                          COUNT(DISTINCT chat_id) AS sources
                   FROM telegram_messages"""
            ).fetchone()
            enabled = self._conn.execute(
                "SELECT COUNT(*) FROM telegram_sources WHERE enabled=1"
            ).fetchone()
        return {
            "messages": int(row["messages"]),
            "tokens": int(row["tokens"]),
            "sources": int(row["sources"]),
            "enabled_sources": int(enabled[0]),
        }

    def lexicon_keys(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT canonical_key FROM lexicon_entries")
            return {str(row[0]) for row in rows}

    def lexicon_training_rows(self) -> list[tuple[str, int, int]]:
        """Return unique canonical words with token and document support."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT canonical_key, frequency, document_count
                   FROM lexicon_entries ORDER BY canonical_key"""
            ).fetchall()
            return [(str(row[0]), int(row[1]), int(row[2])) for row in rows]

    def lexicon_page(self, start: int = 0, limit: int = 100) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            total = int(self._conn.execute("SELECT count(*) FROM lexicon_entries").fetchone()[0])
            rows = self._conn.execute(
                """SELECT canonical_key, surface_form, frequency, document_count
                   FROM lexicon_entries ORDER BY canonical_key LIMIT ? OFFSET ?""",
                (max(1, min(limit, 500)), max(0, start)),
            ).fetchall()
            return total, [dict(row) for row in rows]

    def save_learned_model(
        self,
        *,
        model_id: str,
        model_type: str,
        normalization_profile: str,
        document_count: int,
        token_count: int,
        lexicon_size: int,
        content_sha256: str,
        metrics: Mapping[str, Any],
        model: Mapping[str, Any],
        morphemes: Iterable[Mapping[str, Any]],
    ) -> None:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO learned_models
                   (model_id, model_type, normalization_profile, trained_at_utc,
                    document_count, token_count, lexicon_size, content_sha256,
                    metrics_json, model_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(model_id) DO UPDATE SET
                     model_type=excluded.model_type,
                     normalization_profile=excluded.normalization_profile,
                     trained_at_utc=excluded.trained_at_utc,
                     document_count=excluded.document_count,
                     token_count=excluded.token_count,
                     lexicon_size=excluded.lexicon_size,
                     content_sha256=excluded.content_sha256,
                     metrics_json=excluded.metrics_json,
                     model_json=excluded.model_json""",
                (model_id, model_type, normalization_profile, now, document_count,
                 token_count, lexicon_size, content_sha256, json_text(metrics), json_text(model)),
            )
            conn.execute("DELETE FROM learned_morphemes WHERE model_id=?", (model_id,))
            for row in morphemes:
                conn.execute(
                    """INSERT INTO learned_morphemes
                       (model_id, kind, form, supporting_stem_types, token_support,
                        productivity, examples_json) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (model_id, str(row["kind"]), str(row["form"]),
                     int(row["supporting_stem_types"]), int(row["token_support"]),
                     float(row["productivity"]), json_text(row["examples"])),
                )

    def load_learned_model(self, model_id: str = "corpus-brain-v1") -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM learned_models WHERE model_id=?", (model_id,)
            ).fetchone()
            if row is None:
                return None
            value = dict(row)
            value["metrics"] = json.loads(value.pop("metrics_json"))
            value["model"] = json.loads(value.pop("model_json"))
            return value

    def learned_morphemes(self, model_id: str = "corpus-brain-v1", limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT kind, form, supporting_stem_types, token_support,
                          productivity, examples_json
                   FROM learned_morphemes WHERE model_id=?
                   ORDER BY supporting_stem_types DESC, token_support DESC LIMIT ?""",
                (model_id, max(1, min(limit, 500))),
            ).fetchall()
            values = [dict(row) for row in rows]
            for value in values:
                value["examples"] = json.loads(value.pop("examples_json"))
            return values

    def lexicon_size(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT count(*) FROM lexicon_entries").fetchone()[0])

    def verified_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT count(*) FROM verified_words").fetchone()[0])

    def decision_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT count(*) FROM filter_decisions").fetchone()[0])

    def create_crawl_run(self, run_id: str, config: Mapping[str, Any]) -> None:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO crawl_runs
                   (run_id, state, config_json, started_at_utc, updated_at_utc)
                   VALUES (?, 'running', ?, ?, ?)""",
                (run_id, json_text(config), now, now),
            )

    def add_crawl_frontier(
        self,
        items: Iterable[Mapping[str, Any]],
        max_domains: int,
        run_id: str,
    ) -> tuple[int, int]:
        """Add canonical public URLs; return (inserted, domain-cap rejects)."""
        inserted = rejected = 0
        now = utc_now()
        with self.transaction() as conn:
            domains = {
                str(row[0]) for row in conn.execute(
                    "SELECT DISTINCT domain FROM crawl_frontier WHERE run_id=?", (run_id,)
                )
            }
            for item in items:
                domain = str(item["domain"])
                url = str(item["canonical_url"])
                url_hash = str(item["url_hash"])
                if domain not in domains and len(domains) >= max_domains:
                    rejected += 1
                    continue
                cur = conn.execute(
                    """INSERT INTO crawl_frontier
                       (url_hash, run_id, canonical_url, domain, depth, priority, anchor_text,
                        discovered_from, status, retries, created_at_utc, last_seen_utc)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?)
                       ON CONFLICT(canonical_url) DO UPDATE SET
                         run_id=excluded.run_id,
                         priority=max(crawl_frontier.priority, excluded.priority),
                         depth=min(crawl_frontier.depth, excluded.depth),
                         anchor_text=CASE WHEN excluded.priority > crawl_frontier.priority
                                          THEN excluded.anchor_text ELSE crawl_frontier.anchor_text END,
                         status='queued',
                         last_seen_utc=excluded.last_seen_utc
                       WHERE crawl_frontier.run_id != excluded.run_id
                          OR crawl_frontier.status IN ('queued', 'failed')""",
                    (url_hash, run_id, url, domain, int(item["depth"]), float(item["priority"]),
                     str(item.get("anchor_text", ""))[:500], item.get("discovered_from"), now, now),
                )
                inserted += max(cur.rowcount, 0)
                domains.add(domain)
        return inserted, rejected

    def claim_crawl_frontier(self, limit: int, run_id: str) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT url_hash, run_id, canonical_url, domain, depth, priority, anchor_text,
                          retries FROM crawl_frontier WHERE status='queued' AND run_id=?
                   ORDER BY priority DESC, depth ASC, created_at_utc ASC LIMIT ?""",
                (run_id, max(1, min(limit, 100))),
            ).fetchall()
            now = utc_now()
            for row in rows:
                conn.execute(
                    "UPDATE crawl_frontier SET status='fetching', retries=retries+1, last_seen_utc=? WHERE url_hash=?",
                    (now, row["url_hash"]),
                )
            conn.execute(
                "UPDATE crawl_runs SET processed_pages=processed_pages+?, updated_at_utc=? WHERE run_id=?",
                (len(rows), now, run_id),
            )
            return [dict(row) for row in rows]

    def set_crawl_frontier_status(self, url_hash: str, status: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE crawl_frontier SET status=?, last_seen_utc=? WHERE url_hash=?",
                (status, utc_now(), url_hash),
            )

    def save_crawl_page(self, page: Mapping[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO pages
                   (url_hash, run_id, canonical_url, fetched_at_utc, status_code, content_type,
                    content_hash, lang_score, title, text_chars, token_count,
                    distinct_token_count, accepted, rejection_reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(url_hash) DO UPDATE SET
                     run_id=excluded.run_id,
                     canonical_url=excluded.canonical_url,
                     fetched_at_utc=excluded.fetched_at_utc,
                     status_code=excluded.status_code,
                     content_type=excluded.content_type,
                     content_hash=excluded.content_hash,
                     lang_score=excluded.lang_score,
                     title=excluded.title,
                     text_chars=excluded.text_chars,
                     token_count=excluded.token_count,
                     distinct_token_count=excluded.distinct_token_count,
                     accepted=excluded.accepted,
                     rejection_reason=excluded.rejection_reason""",
                (page["url_hash"], page["run_id"], page["canonical_url"], utc_now(), int(page["status_code"]),
                 str(page.get("content_type", "")), page.get("content_hash"),
                 float(page.get("lang_score", 0)), str(page.get("title", ""))[:500],
                 int(page.get("text_chars", 0)), int(page.get("token_count", 0)),
                 int(page.get("distinct_token_count", 0)), int(bool(page.get("accepted"))),
                 page.get("rejection_reason")),
            )

    def save_quarantine_tokens(self, rows: Iterable[Mapping[str, Any]]) -> int:
        inserted = 0
        with self.transaction() as conn:
            for row in rows:
                cur = conn.execute(
                    """INSERT INTO quarantine_tokens
                       (token_key, surface_form, source_url, reason, observed_at_utc)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(token_key, source_url, reason) DO NOTHING""",
                    (row["token_key"], row["surface_form"], row["source_url"],
                     row["reason"], utc_now()),
                )
                inserted += max(cur.rowcount, 0)
        return inserted

    def update_crawl_run(self, run_id: str, state: str, error: str | None = None) -> None:
        finished = utc_now() if state in {"stopped", "complete", "error"} else None
        with self.transaction() as conn:
            conn.execute(
                """UPDATE crawl_runs SET state=?, updated_at_utc=?, finished_at_utc=?,
                   error_message=? WHERE run_id=?""",
                (state, utc_now(), finished, error[:4000] if error else None, run_id),
            )

    def recover_crawl_run(self) -> None:
        """On process restart, return in-flight URLs to the durable queue and pause."""
        with self.transaction() as conn:
            conn.execute(
                "UPDATE crawl_frontier SET status='queued', last_seen_utc=? WHERE status='fetching'",
                (utc_now(),),
            )
            conn.execute(
                """UPDATE crawl_runs SET state='paused', updated_at_utc=?
                   WHERE state IN ('running', 'stopping')""",
                (utc_now(),),
            )

    def reset_fetching_frontier(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE crawl_frontier SET status='queued', last_seen_utc=? WHERE status='fetching'",
                (utc_now(),),
            )

    def crawl_run_processed(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT processed_pages FROM crawl_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            return int(row[0]) if row else 0

    def crawl_run_queued(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT count(*) FROM crawl_frontier WHERE run_id=? AND status='queued'",
                (run_id,),
            ).fetchone()
            return int(row[0] or 0)

    def crawl_domain_page_count(self, run_id: str, domain: str) -> int:
        with self._lock:
            row = self._conn.execute(
                """SELECT count(*) FROM pages p JOIN crawl_frontier f USING(url_hash)
                   WHERE p.run_id=? AND f.domain=?""",
                (run_id, domain),
            ).fetchone()
            return int(row[0] or 0)

    def latest_crawl_run(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM crawl_runs ORDER BY started_at_utc DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            value = dict(row)
            value["config"] = json.loads(value.pop("config_json"))
            return value

    def crawl_stats(self, run_id: str | None = None) -> dict[str, int]:
        with self._lock:
            if run_id:
                frontier_rows = self._conn.execute(
                    "SELECT status, count(*) FROM crawl_frontier WHERE run_id=? GROUP BY status",
                    (run_id,),
                )
            else:
                frontier_rows = self._conn.execute(
                    "SELECT status, count(*) FROM crawl_frontier GROUP BY status"
                )
            frontier = {str(row[0]): int(row[1]) for row in frontier_rows}
            if run_id:
                pages = self._conn.execute(
                    """SELECT count(*), sum(accepted), coalesce(sum(token_count), 0),
                              coalesce(sum(distinct_token_count), 0)
                       FROM pages WHERE run_id=?""",
                    (run_id,),
                ).fetchone()
            else:
                pages = self._conn.execute(
                """SELECT count(*), sum(accepted), coalesce(sum(token_count), 0),
                          coalesce(sum(distinct_token_count), 0)
                   FROM pages"""
                ).fetchone()
            return {
                "queued": frontier.get("queued", 0),
                "fetching": frontier.get("fetching", 0),
                "fetched": frontier.get("fetched", 0),
                "failed": frontier.get("failed", 0),
                "rejected": frontier.get("rejected", 0),
                "skipped": frontier.get("skipped", 0),
                "pages": int(pages[0] or 0),
                "amharic_pages": int(pages[1] or 0),
                "tokens": int(pages[2] or 0),
                "page_distinct_tokens": int(pages[3] or 0),
                "quarantined_tokens": int(self._conn.execute(
                    "SELECT count(*) FROM quarantine_tokens"
                ).fetchone()[0]),
                "domains": int(self._conn.execute(
                    "SELECT count(DISTINCT domain) FROM crawl_frontier" +
                    (" WHERE run_id=?" if run_id else ""),
                    (run_id,) if run_id else (),
                ).fetchone()[0]),
            }

    def recent_crawl_pages(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT canonical_url, fetched_at_utc, status_code, lang_score,
                          title, token_count, accepted, rejection_reason
                   FROM pages ORDER BY fetched_at_utc DESC LIMIT ?""",
                (max(1, min(limit, 100)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def iter_lexicon_export_rows(
        self,
        dataset: str = "raw",
        minimum_frequency: int = 1,
        minimum_length: int = 1,
        maximum_length: int = 100,
    ) -> Iterator[dict[str, Any]]:
        """Yield bounded pages of unique word rows for download endpoints."""
        if dataset not in {"raw", "verified", "all"}:
            raise ValueError("dataset must be raw, verified, or all")
        base = """SELECT e.canonical_key AS normalized_word, e.surface_form AS word,
                         e.frequency, e.document_count,
                         CASE WHEN v.canonical_key IS NULL THEN 'raw' ELSE 'verified' END AS status
                  FROM lexicon_entries e
                  LEFT JOIN verified_words v ON v.canonical_key=e.canonical_key
                  WHERE e.frequency>=? AND length(e.canonical_key) BETWEEN ? AND ?"""
        params: list[Any] = [max(1, minimum_frequency), max(1, minimum_length), max(1, maximum_length)]
        if dataset == "verified":
            base += " AND v.canonical_key IS NOT NULL"
        elif dataset == "raw":
            base += " AND v.canonical_key IS NULL"
        base += " ORDER BY e.canonical_key"
        if self._backend == "postgres":
            connection = _PostgresConnection.connect(
                "postgresql://" + self.path[len("postgres://"):] if self.path.startswith("postgres://") else self.path
            )
            cursor = None
            try:
                cursor = connection.execute(base, params)
                while True:
                    rows = cursor.fetchmany(1000)
                    if not rows:
                        break
                    for row in rows:
                        yield dict(row)
            finally:
                if cursor is not None:
                    cursor.close()
                connection.close()
        elif self.path != ":memory:":
            connection = sqlite3.connect(self.path, timeout=30.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            cursor = None
            try:
                cursor = connection.execute(base, params)
                while True:
                    rows = cursor.fetchmany(1000)
                    if not rows:
                        break
                    for row in rows:
                        yield dict(row)
            finally:
                if cursor is not None:
                    cursor.close()
                connection.close()
        else:
            with self._lock:
                cursor = self._conn.execute(base, params)
                try:
                    while True:
                        rows = cursor.fetchmany(1000)
                        if not rows:
                            break
                        for row in rows:
                            yield dict(row)
                finally:
                    cursor.close()

    def export_summary(
        self,
        dataset: str = "raw",
        minimum_frequency: int = 1,
        minimum_length: int = 1,
        maximum_length: int = 100,
    ) -> dict[str, Any]:
        if dataset not in {"raw", "verified", "all"}:
            raise ValueError("dataset must be raw, verified, or all")
        where = "e.frequency>=? AND length(e.canonical_key) BETWEEN ? AND ?"
        params: list[Any] = [max(1, minimum_frequency), max(1, minimum_length), max(1, maximum_length)]
        if dataset == "verified":
            where += " AND v.canonical_key IS NOT NULL"
        elif dataset == "raw":
            where += " AND v.canonical_key IS NULL"
        with self._lock:
            row = self._conn.execute(
                """SELECT count(*), coalesce(sum(e.frequency), 0)
                   FROM lexicon_entries e
                   LEFT JOIN verified_words v ON v.canonical_key=e.canonical_key
                   WHERE """ + where,
                params,
            ).fetchone()
            return {"words": int(row[0]), "token_frequency": int(row[1])}

    def dashboard_stats(self) -> dict[str, int]:
        with self._lock:
            queries = {
                "documents": "SELECT count(*) FROM documents",
                "lexicon_words": "SELECT count(*) FROM lexicon_entries",
                "token_occurrences": "SELECT coalesce(sum(frequency), 0) FROM lexicon_entries",
                "verified_words": "SELECT count(*) FROM verified_words",
                "decisions": "SELECT count(*) FROM filter_decisions",
                "crawl_pages": "SELECT count(*) FROM pages",
                "crawl_queue": "SELECT count(*) FROM crawl_frontier WHERE status='queued'",
            }
            return {
                name: int(self._conn.execute(query).fetchone()[0])
                for name, query in queries.items()
            }

    def recent_documents(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT document_id, source_uri, sha256, media_type, ingested_at_utc, metadata_json
                   FROM documents ORDER BY document_id DESC LIMIT ?""",
                (max(1, min(limit, 100)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def cleaned_document_corpus(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT cleaned_text FROM document_texts ORDER BY document_id"
            ).fetchall()
            return [str(row[0]) for row in rows]

    def recent_decisions(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT canonical_key, surface_form, outcome, confidence, reason,
                          created_at_utc
                   FROM filter_decisions ORDER BY decision_id DESC LIMIT ?""",
                (max(1, min(limit, 100)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def store_morph_analyses(
        self, canonical_key: str, analyzer_id: str, analyses: Any
    ) -> None:
        self.save_verification_batch(
            [],
            [(canonical_key, analyzer_id, analyses)],
        )

    def save_decision(
        self,
        canonical_key: str,
        surface_form: str,
        outcome: str,
        confidence: float,
        reason: str,
        evidence: Mapping[str, Any],
    ) -> int:
        return self.save_verification_batch(
            [(canonical_key, surface_form, outcome, confidence, reason, evidence)]
        )[0]

    def save_verification_batch(
        self,
        decisions: Iterable[
            tuple[str, str, str, float, str, Mapping[str, Any]]
        ],
        morph_analyses: Iterable[tuple[str, str, Any]] = (),
    ) -> list[int]:
        """Atomically persist a bounded set of analyses and decision projections."""
        now = utc_now()
        decision_ids: list[int] = []
        with self.transaction() as conn:
            for canonical_key, analyzer_id, analyses in morph_analyses:
                conn.execute(
                    """INSERT INTO morph_candidates
                       (canonical_key, analyzer_id, analyses_json, updated_at_utc)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(canonical_key, analyzer_id) DO UPDATE SET
                         analyses_json=excluded.analyses_json,
                         updated_at_utc=excluded.updated_at_utc""",
                    (canonical_key, analyzer_id, json_text(analyses), now),
                )
            for canonical_key, surface_form, outcome, confidence, reason, evidence in decisions:
                cur = conn.execute(
                    """INSERT INTO filter_decisions
                       (canonical_key, surface_form, outcome, confidence, reason,
                        evidence_json, created_at_utc)
                       VALUES (?, ?, ?, ?, ?, ?, ?)
                       RETURNING decision_id""",
                    (canonical_key, surface_form, outcome, confidence, reason,
                     json_text(evidence), now),
                )
                decision_id = int(cur.fetchone()[0])
                decision_ids.append(decision_id)
                if outcome == "accept":
                    conn.execute(
                        """INSERT INTO verified_words
                           (canonical_key, surface_form, confidence, match_type,
                            decision_id, provenance_json, verified_at_utc)
                           VALUES (?, ?, ?, ?, ?, ?, ?)
                           ON CONFLICT(canonical_key) DO UPDATE SET
                             surface_form=excluded.surface_form,
                             confidence=max(verified_words.confidence, excluded.confidence),
                             match_type=excluded.match_type,
                             decision_id=excluded.decision_id,
                             provenance_json=excluded.provenance_json,
                             verified_at_utc=excluded.verified_at_utc""",
                        (canonical_key, surface_form, confidence, reason, decision_id,
                         json_text(evidence), now),
                    )
        return decision_ids
