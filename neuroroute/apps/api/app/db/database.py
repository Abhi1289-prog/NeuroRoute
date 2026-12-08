"""Database connection manager, transaction helper, and SQL migration runner."""
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple


class Database:
    """Thread-safe SQLite database wrapper with PostgreSQL-compatible SQL migrations."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._shared_memory_conn: Optional[sqlite3.Connection] = None
        if db_path == ":memory:":
            self._shared_memory_conn = self._create_connection()

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            isolation_level=None,  # Explicit transaction control
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        with self._lock:
            if self._shared_memory_conn is not None:
                yield self._shared_memory_conn
            else:
                conn = self._create_connection()
                try:
                    yield conn
                finally:
                    conn.close()

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        with self.connection() as conn:
            conn.execute("BEGIN;")
            try:
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> None:
        with self.transaction() as conn:
            conn.execute(sql, params)

    def fetch_one(
        self, sql: str, params: Tuple[Any, ...] = ()
    ) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            cur = conn.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def fetch_all(
        self, sql: str, params: Tuple[Any, ...] = ()
    ) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            cur = conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def run_migrations(self, migrations_dir: Path) -> List[str]:
        """Apply pending *.sql migrations in lexical order."""
        applied: List[str] = []
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                );
                """
            )
            existing = {
                row["version"]
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            sql_files = sorted(migrations_dir.glob("*.sql"))
            for sql_file in sql_files:
                version = sql_file.name
                if version in existing:
                    continue
                script = sql_file.read_text(encoding="utf-8")
                # executescript commits any open transaction first, so run statements sequentially
                for stmt in _split_sql_statements(script):
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (?)", (version,)
                )
                applied.append(version)
        return applied

    def health_check(self) -> bool:
        try:
            row = self.fetch_one("SELECT 1 AS ok;")
            return bool(row and row.get("ok") == 1)
        except Exception:
            return False


def _split_sql_statements(script: str) -> Iterable[str]:
    """Split SQL script into executable statements, ignoring comments and blanks."""
    buffer: List[str] = []
    in_single_quote = False
    for line in script.splitlines():
        stripped = line.strip()
        if not in_single_quote and (not stripped or stripped.startswith("--")):
            continue
        for ch in line:
            if ch == "'":
                in_single_quote = not in_single_quote
            buffer.append(ch)
            if ch == ";" and not in_single_quote:
                stmt = "".join(buffer).strip()
                buffer.clear()
                if stmt and stmt != ";":
                    yield stmt
        buffer.append("\n")
    tail = "".join(buffer).strip()
    if tail and tail != ";":
        yield tail
