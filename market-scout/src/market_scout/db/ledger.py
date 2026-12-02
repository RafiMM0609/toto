"""Enterprise SQLite Audit Ledger recording historical execution runs, scores, and telemetry."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class ResearchLedger:
    """Persistent database tracking every market research execution, quality score, and token telemetry."""

    def __init__(self, db_path: Optional[Path] = None, reports_dir: Optional[Path] = None):
        if db_path is None:
            base_dir = Path(reports_dir) if reports_dir is not None else Path("reports")
            base_dir.mkdir(parents=True, exist_ok=True)
            db_path = base_dir / "market_scout_ledger.db"
        else:
            db_path = Path(db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)

        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create tables if they do not exist and run lightweight schema migrations."""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS research_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_uuid TEXT UNIQUE NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    status TEXT NOT NULL, -- RUNNING | SUCCESS | FAILED
                    niche TEXT NOT NULL,
                    audit_score INTEGER DEFAULT 0,
                    queries_attempted INTEGER DEFAULT 0,
                    queries_successful INTEGER DEFAULT 0,
                    total_delay_seconds REAL DEFAULT 0.0,
                    tokens_prompt INTEGER DEFAULT 0,
                    tokens_completion INTEGER DEFAULT 0,
                    revisions_count INTEGER DEFAULT 0,
                    report_path TEXT,
                    error_message TEXT,
                    workflow_mode TEXT DEFAULT 'direct',
                    scout_provider TEXT,
                    search_engine TEXT DEFAULT '',
                    duration_seconds REAL DEFAULT 0.0,
                    source_total INTEGER,
                    source_matched INTEGER
                )
            """)

            cursor = conn.execute("PRAGMA table_info(research_runs)")
            existing_cols = {row["name"] for row in cursor.fetchall()}
            migrations = {
                "workflow_mode": "ALTER TABLE research_runs ADD COLUMN workflow_mode TEXT DEFAULT 'direct'",
                "scout_provider": "ALTER TABLE research_runs ADD COLUMN scout_provider TEXT",
                "search_engine": "ALTER TABLE research_runs ADD COLUMN search_engine TEXT DEFAULT ''",
                "duration_seconds": "ALTER TABLE research_runs ADD COLUMN duration_seconds REAL DEFAULT 0.0",
                "source_total": "ALTER TABLE research_runs ADD COLUMN source_total INTEGER",
                "source_matched": "ALTER TABLE research_runs ADD COLUMN source_matched INTEGER",
            }
            for col_name, ddl in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(ddl)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS provider_progress (
                    id INTEGER PRIMARY KEY,
                    run_uuid TEXT NOT NULL REFERENCES research_runs(run_uuid),
                    timestamp TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    message TEXT NOT NULL,
                    data TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS provider_progress_by_run ON provider_progress(run_uuid, id)")
            conn.commit()

    def log_provider_progress(self, run_uuid: str, event: Dict[str, Any]) -> None:
        data = dict(event.get("data") or {})
        if event.get("type"):
            data.setdefault("event_type", str(event["type"]))
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO provider_progress (run_uuid, timestamp, stage, message, data)
                VALUES (?, ?, ?, ?, ?)
            """, (run_uuid, event["timestamp"], event["stage"], event["message"], json.dumps(data)))

    def get_provider_progress(self, run_uuid: str) -> Optional[List[Dict[str, Any]]]:
        with self._get_connection() as conn:
            if conn.execute("SELECT 1 FROM research_runs WHERE run_uuid = ?", (run_uuid,)).fetchone() is None:
                return None
            rows = conn.execute("""
                SELECT timestamp, stage, message, data
                FROM provider_progress WHERE run_uuid = ? ORDER BY id
            """, (run_uuid,))
            result = []
            for row in rows:
                parsed = json.loads(row["data"])
                ev_type = parsed.get("event_type") or "provider_progress"
                result.append({**dict(row), "type": ev_type, "data": parsed})
            return result

    def log_start(self, run_uuid: str, niche: str, workflow_mode: str = "direct", scout_provider: Optional[str] = None) -> None:
        """Log initiation of a research cycle."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO research_runs (run_uuid, started_at, status, niche, workflow_mode, scout_provider)
                VALUES (?, ?, 'RUNNING', ?, ?, ?)
            """, (run_uuid, datetime.now().isoformat(), niche, workflow_mode, scout_provider))
            conn.commit()

    def log_success(
        self,
        run_uuid: str,
        audit_score: int,
        queries_attempted: int,
        queries_successful: int,
        total_delay_seconds: float,
        tokens_prompt: int,
        tokens_completion: int,
        revisions_count: int,
        report_path: str,
        search_engine: str = "",
        duration_seconds: float = 0.0,
        source_total: Optional[int] = None,
        source_matched: Optional[int] = None,
    ) -> None:
        """Record successful completion with full telemetry."""
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE research_runs
                SET completed_at = ?,
                    status = 'SUCCESS',
                    audit_score = ?,
                    queries_attempted = ?,
                    queries_successful = ?,
                    total_delay_seconds = ?,
                    tokens_prompt = ?,
                    tokens_completion = ?,
                    revisions_count = ?,
                    report_path = ?,
                    search_engine = ?,
                    duration_seconds = ?,
                    source_total = ?,
                    source_matched = ?
                WHERE run_uuid = ?
            """, (
                datetime.now().isoformat(),
                audit_score,
                queries_attempted,
                queries_successful,
                total_delay_seconds,
                tokens_prompt,
                tokens_completion,
                revisions_count,
                report_path,
                search_engine,
                duration_seconds,
                source_total,
                source_matched,
                run_uuid,
            ))
            conn.commit()

    def log_failure(self, run_uuid: str, error_message: str, duration_seconds: float = 0.0) -> None:
        """Record failure event."""
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE research_runs
                SET completed_at = ?,
                    status = 'FAILED',
                    error_message = ?,
                    duration_seconds = ?
                WHERE run_uuid = ?
            """, (datetime.now().isoformat(), error_message, duration_seconds, run_uuid))
            conn.commit()

    def get_recent_runs(self, limit: int = 15) -> List[Dict[str, Any]]:
        """Retrieve recent runs for CLI reporting and dashboard view."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT id, run_uuid, started_at, completed_at, status, niche, audit_score,
                       queries_attempted, queries_successful, total_delay_seconds,
                       (tokens_prompt + tokens_completion) as total_tokens,
                       revisions_count, report_path, error_message,
                       COALESCE(workflow_mode, 'direct') as workflow_mode,
                       COALESCE(search_engine, '') as search_engine,
                       COALESCE(duration_seconds, 0.0) as duration_seconds,
                       scout_provider, source_total, source_matched
                FROM research_runs
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Compute aggregate KPIs across all persisted research runs."""
        with self._get_connection() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as total_runs,
                    SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END) as success_runs,
                    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) as failed_runs,
                    AVG(CASE WHEN status = 'SUCCESS' AND audit_score > 0 THEN audit_score END) as avg_audit_score,
                    COALESCE(SUM(tokens_prompt + tokens_completion), 0) as total_tokens,
                    COALESCE(SUM(queries_successful), 0) as total_queries_successful,
                    AVG(CASE WHEN status = 'SUCCESS' AND duration_seconds > 0 THEN duration_seconds END) as avg_duration_seconds
                FROM research_runs
            """).fetchone()

        total_runs = int(row["total_runs"] or 0)
        success_runs = int(row["success_runs"] or 0)
        failed_runs = int(row["failed_runs"] or 0)
        success_rate = round((success_runs / total_runs) * 100, 1) if total_runs > 0 else 0.0
        return {
            "total_runs": total_runs,
            "success_runs": success_runs,
            "failed_runs": failed_runs,
            "success_rate": success_rate,
            "avg_audit_score": round(float(row["avg_audit_score"]), 1) if row["avg_audit_score"] is not None else 0.0,
            "total_tokens": int(row["total_tokens"] or 0),
            "total_queries_successful": int(row["total_queries_successful"] or 0),
            "avg_duration_seconds": round(float(row["avg_duration_seconds"]), 1) if row["avg_duration_seconds"] is not None else 0.0,
        }
