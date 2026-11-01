"""Enterprise SQLite Audit Ledger recording historical execution runs, scores, and telemetry."""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional


class ResearchLedger:
    """Persistent database tracking every market research execution, quality score, and token telemetry."""

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            reports_dir = Path("reports")
            reports_dir.mkdir(parents=True, exist_ok=True)
            db_path = reports_dir / "market_scout_ledger.db"

        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create tables if they do not exist."""
        with self._get_connection() as conn:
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
                    error_message TEXT
                )
            """)
            conn.commit()

    def log_start(self, run_uuid: str, niche: str) -> None:
        """Log initiation of a research cycle."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO research_runs (run_uuid, started_at, status, niche)
                VALUES (?, ?, 'RUNNING', ?)
            """, (run_uuid, datetime.now().isoformat(), niche))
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
                    report_path = ?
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
                run_uuid,
            ))
            conn.commit()

    def log_failure(self, run_uuid: str, error_message: str) -> None:
        """Record failure event."""
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE research_runs
                SET completed_at = ?,
                    status = 'FAILED',
                    error_message = ?
                WHERE run_uuid = ?
            """, (datetime.now().isoformat(), error_message, run_uuid))
            conn.commit()

    def get_recent_runs(self, limit: int = 15) -> List[Dict[str, Any]]:
        """Retrieve recent runs for CLI reporting and dashboard view."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT id, run_uuid, started_at, completed_at, status, niche, audit_score,
                       queries_attempted, queries_successful, total_delay_seconds,
                       (tokens_prompt + tokens_completion) as total_tokens,
                       revisions_count, report_path, error_message
                FROM research_runs
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
