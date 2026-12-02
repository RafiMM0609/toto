"""Zero-dependency local Web Dashboard UI server for Market Scout (stdlib http.server + SSE)."""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

from rich.console import Console
from rich.panel import Panel

from ..config import AppConfig, load_config
from ..db.ledger import ResearchLedger
from ..pipeline import MarketScoutPipeline
from .diagnostics import detect_scout_providers, run_diagnostics

console = Console()


class RunManager:
    """Thread-safe manager coordinating single active pipeline execution and SSE streaming."""

    _STAGE_KEYS = ("scout", "validator", "analyst", "critic", "compile")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.status: str = "idle"  # idle | running | completed | failed
        self.job_id: str = ""
        self.niche: str = ""
        self.workflow_mode: str = ""
        self.scout_provider: str = ""
        self.source_summary: Dict[str, Any] = {}
        self.started_at: str = ""
        self.events: List[Dict[str, Any]] = []
        self._event_offset = 0
        self.stages: Dict[str, Dict[str, Any]] = self._fresh_stages()
        self.audit_score: Optional[int] = None
        self.revisions_count: int = 0
        self.last_result: Dict[str, Any] = {}
        self.last_error: str = ""

    @classmethod
    def _fresh_stages(cls) -> Dict[str, Dict[str, Any]]:
        return {
            key: {"status": "PENDING", "detail": "Waiting", "started_at": None, "elapsed": None}
            for key in cls._STAGE_KEYS
        }

    def start_run(self, run_config: AppConfig) -> str:
        with self._lock:
            if self.status == "running":
                raise RuntimeError("A research mission is already running.")

            self.job_id = str(uuid.uuid4())
            self.status = "running"
            self.niche = run_config.market.niche
            self.workflow_mode = run_config.acp.get_effective_workflow_mode()
            self.scout_provider = run_config.acp.get_provider_label() if run_config.acp.uses_acp_for("scout") else "Direct search"
            self.source_summary = {}
            self.started_at = datetime.now().isoformat()
            self._event_offset += len(self.events)
            self.events = []
            self.stages = self._fresh_stages()
            self.audit_score = None
            self.revisions_count = 0
            self.last_result = {}
            self.last_error = ""
            job_id = self.job_id

        worker = threading.Thread(
            target=self._run_worker,
            args=(job_id, run_config),
            daemon=True,
        )
        worker.start()
        return job_id

    def _run_worker(self, job_id: str, run_config: AppConfig) -> None:
        try:
            pipeline = MarketScoutPipeline(run_config)
            pipeline.run(event_callback=self.on_event, quiet_console=True)
        except Exception as exc:
            with self._lock:
                if self.job_id == job_id and self.status == "running":
                    self.status = "failed"
                    self.last_error = str(exc)
                    self.events.append({
                        "type": "pipeline_error",
                        "stage": "",
                        "message": str(exc),
                        "timestamp": datetime.now().isoformat(),
                        "data": {"error": str(exc)},
                    })
                    self._cond.notify_all()

    def on_event(self, event: Dict[str, Any]) -> None:
        if event.get("type") == "stream_chunk":
            return
        with self._lock:
            ev_type = event.get("type", "log")
            stage = event.get("stage", "")
            msg = str(event.get("message", ""))
            data = event.get("data") or {}
            now_mono = time.monotonic()

            if ev_type == "stage_start" and stage in self.stages:
                st = self.stages[stage]
                st["status"] = "REVISING" if data.get("revision") else "RUNNING"
                st["detail"] = msg
                st["started_at"] = now_mono
                st["elapsed"] = None

            elif ev_type == "stage_complete" and stage in self.stages:
                st = self.stages[stage]
                if st["started_at"] is not None:
                    st["elapsed"] = round(now_mono - st["started_at"], 1)
                st["status"] = "FALLBACK" if data.get("fallback_from") else "DONE"
                st["detail"] = msg
                if stage == "validator":
                    self.source_summary = data

            elif ev_type == "audit_result":
                self.audit_score = data.get("score")
                if not data.get("approved") and data.get("iteration", 1) == 1:
                    self.revisions_count += 1

            elif ev_type == "pipeline_complete":
                self.status = "completed"
                self.last_result = data

            elif ev_type == "pipeline_error":
                self.status = "failed"
                self.last_error = str(data.get("error") or msg)
                if stage in self.stages:
                    st = self.stages[stage]
                    st["status"] = "FAILED"
                    st["detail"] = self.last_error
                    if st["started_at"] is not None:
                        st["elapsed"] = round(now_mono - st["started_at"], 1)

            self.events.append(event)
            if len(self.events) > 400:
                self._event_offset += len(self.events) - 400
                self.events = self.events[-400:]
            self._cond.notify_all()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            stages_clean = {}
            now_mono = time.monotonic()
            for k, v in self.stages.items():
                elapsed = v["elapsed"]
                if elapsed is None and v["started_at"] is not None and v["status"] in {"RUNNING", "REVISING"}:
                    elapsed = round(now_mono - v["started_at"], 1)
                stages_clean[k] = {
                    "status": v["status"],
                    "detail": v["detail"],
                    "elapsed": elapsed,
                }
            return {
                "status": self.status,
                "job_id": self.job_id,
                "niche": self.niche,
                "workflow_mode": self.workflow_mode,
                "scout_provider": self.scout_provider,
                "source_summary": self.source_summary,
                "started_at": self.started_at,
                "stages": stages_clean,
                "audit_score": self.audit_score,
                "revisions_count": self.revisions_count,
                "last_result": self.last_result,
                "last_error": self.last_error,
                "events_count": self._event_offset + len(self.events),
                "events": list(self.events[-150:]),
            }

    def wait_next_events(self, cursor: int, timeout: float = 10.0) -> tuple[List[Dict[str, Any]], int, str]:
        with self._lock:
            if cursor >= self._event_offset + len(self.events) and self.status == "running":
                self._cond.wait(timeout=timeout)
            batch = self.events[max(0, cursor - self._event_offset):]
            return batch, self._event_offset + len(self.events), self.status


def _sanitize_config(cfg: AppConfig) -> Dict[str, Any]:
    """Return UI-safe config payload with secrets masked/redacted."""
    return {
        "market": {
            "niche": cfg.market.niche,
            "target_audience": cfg.market.target_audience,
            "competitors": list(cfg.market.competitors),
            "keywords": list(cfg.market.keywords),
            "geography": cfg.market.geography,
            "platform": cfg.market.platform,
        },
        "llm": {
            "provider": cfg.llm.provider,
            "default_model": cfg.llm.default_model,
            "scout_model": cfg.llm.get_model_for_agent("scout"),
            "analyst_model": cfg.llm.get_model_for_agent("analyst"),
            "critic_model": cfg.llm.get_model_for_agent("critic"),
            "has_api_key": bool(cfg.llm.get_api_key()),
        },
        "search": {
            "engine": cfg.search.get_effective_engine(),
            "max_queries": cfg.search.max_queries,
            "direct_agentic": cfg.search.direct_agentic,
            "has_exa_key": bool(cfg.search.get_exa_api_key()),
            "has_tavily_key": bool(cfg.search.get_tavily_api_key()),
        },
        "acp": {
            "enabled": cfg.acp.enabled,
            "workflow_mode": cfg.acp.get_effective_workflow_mode(),
            "provider": cfg.acp.get_effective_provider(),
            "providers": detect_scout_providers(cfg.acp),
            "command": cfg.acp.get_effective_command(),
            "model": cfg.acp.model or "",
            "scout_model": cfg.acp.get_model_for_role("scout") or "",
            "analyst_model": cfg.acp.get_model_for_role("analyst") or "",
            "critic_model": cfg.acp.get_model_for_role("critic") or "",
            "enable_exa": cfg.acp.get_effective_enable_exa(),
            "max_tool_calls": cfg.acp.max_tool_calls,
            "fallback_to_search_tool": cfg.acp.fallback_to_search_tool,
        },
        "output": {
            "reports_dir": cfg.output.reports_dir,
            "webhook_enabled": cfg.output.webhook.enabled,
        },
    }


def _extract_report_meta(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    niche = ""
    score = ""
    date_generated = ""
    platform = ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = "".join(f.readline() for _ in range(20))
        m_niche = re.search(r"\*\*Target Niche:\*\*\s*(.+)", head)
        m_date = re.search(r"\*\*Date Generated:\*\*\s*(.+)", head)
        m_plat = re.search(r"\*\*Target Platform:\*\*\s*(.+)", head)
        m_score = re.search(r"\*\*Research Quality & Audit Score:\*\*\s*(\d+/10)", head)
        if m_niche:
            niche = m_niche.group(1).strip()
        if m_date:
            date_generated = m_date.group(1).strip()
        if m_plat:
            platform = m_plat.group(1).strip()
        if m_score:
            score = m_score.group(1).strip()
    except Exception:
        pass

    return {
        "filename": path.name,
        "niche": niche or path.stem,
        "date_generated": date_generated or datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        "platform": platform,
        "audit_score": score,
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def _resolve_safe_report_path(reports_dir: Path, raw_filename: str) -> Optional[Path]:
    """Validate single-segment .md filename strictly inside reports_dir."""
    name = unquote(raw_filename).strip()
    if not name or "/" in name or "\\" in name or name.startswith(".") or not name.endswith(".md"):
        return None
    base = reports_dir.resolve()
    candidate = (base / name).resolve()
    if candidate.parent != base or not candidate.is_file():
        return None
    return candidate


def _load_static_index() -> bytes:
    static_file = Path(__file__).resolve().parent / "static" / "index.html"
    if static_file.is_file():
        return static_file.read_bytes()
    return b"<h1>Market Scout UI static assets missing</h1>"


class MarketScoutWebServer(ThreadingHTTPServer):
    """Multi-threaded local HTTP server exposing Market Scout dashboard & JSON/SSE APIs."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        config_path: Optional[str] = None,
        base_config: Optional[AppConfig] = None,
    ):
        self.config_path = config_path
        self.base_config = base_config or load_config(config_path)
        self.run_manager = RunManager()
        self.index_html = _load_static_index()
        super().__init__(server_address, MarketScoutRequestHandler)

    def current_config(self) -> AppConfig:
        if self.config_path and Path(self.config_path).is_file():
            return load_config(self.config_path)
        return self.base_config.model_copy(deep=True)


class MarketScoutRequestHandler(BaseHTTPRequestHandler):
    """HTTP request router for Market Scout Web UI."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal quiet while serving dashboard requests
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise ValueError("Payload too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _allow_agy(self, cfg: AppConfig) -> bool:
        if cfg.acp.get_effective_provider() != "agy":
            return True
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        try:
            hostname = urlparse("//" + host).hostname
            local_host = hostname == "localhost" or bool(hostname and ip_address(hostname).is_loopback)
            same_origin = not origin or urlparse(origin).netloc.lower() == host
            if local_host and same_origin and ip_address(self.server.server_address[0]).is_loopback:
                return True
        except ValueError:
            pass
        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Antigravity requires a personal dashboard bound to loopback."})
        return False

    def do_GET(self) -> None:  # noqa: N802
        server: MarketScoutWebServer = self.server  # type: ignore[assignment]
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_html(HTTPStatus.OK, server.index_html)
            return

        if path == "/api/config":
            cfg = server.current_config()
            self._send_json(HTTPStatus.OK, _sanitize_config(cfg))
            return

        if path == "/api/doctor":
            cfg = server.current_config()
            query = parse_qs(parsed.query)
            try:
                cfg.acp.select_for_run(
                    provider=query.get("scout_provider", [""])[0],
                    mode=query.get("workflow_mode", [""])[0],
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if not self._allow_agy(cfg):
                return
            self._send_json(HTTPStatus.OK, run_diagnostics(cfg))
            return

        if path == "/api/history":
            cfg = server.current_config()
            ledger = ResearchLedger(reports_dir=Path(cfg.output.reports_dir))
            self._send_json(
                HTTPStatus.OK,
                {
                    "stats": ledger.get_summary_stats(),
                    "runs": ledger.get_recent_runs(limit=30),
                },
            )
            return

        if path == "/api/run/progress":
            run_uuid = parse_qs(parsed.query).get("run_uuid", [""])[0]
            try:
                run_uuid = str(uuid.UUID(run_uuid))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "A valid run UUID is required."})
                return
            cfg = server.current_config()
            ledger = ResearchLedger(reports_dir=Path(cfg.output.reports_dir))
            events = ledger.get_provider_progress(run_uuid)
            if events is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Research run not found."})
                return
            self._send_json(HTTPStatus.OK, {"events": events})
            return

        if path == "/api/reports":
            cfg = server.current_config()
            reports_dir = Path(cfg.output.reports_dir)
            reports_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(
                (p for p in reports_dir.iterdir() if p.is_file() and p.suffix == ".md"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            self._send_json(HTTPStatus.OK, {"reports": [_extract_report_meta(p) for p in files]})
            return

        if path.startswith("/api/reports/"):
            raw_name = path[len("/api/reports/") :]
            if not raw_name or "/" in unquote(raw_name) or "\\" in unquote(raw_name) or ".." in unquote(raw_name):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid report filename"})
                return
            cfg = server.current_config()
            target = _resolve_safe_report_path(Path(cfg.output.reports_dir), raw_name)
            if target is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Report not found"})
                return
            content = target.read_text(encoding="utf-8", errors="replace")
            meta = _extract_report_meta(target)
            meta["content"] = content
            self._send_json(HTTPStatus.OK, meta)
            return

        if path == "/api/run/status":
            self._send_json(HTTPStatus.OK, server.run_manager.snapshot())
            return

        if path == "/api/run/stream":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            cursor = 0
            try:
                snap = server.run_manager.snapshot()
                init_payload = json.dumps({"type": "snapshot", "snapshot": snap})
                self.wfile.write(f"data: {init_payload}\n\n".encode("utf-8"))
                self.wfile.flush()
                cursor = snap["events_count"]

                while True:
                    batch, new_cursor, status = server.run_manager.wait_next_events(cursor, timeout=10.0)
                    if batch:
                        for idx, ev in enumerate(batch, start=new_cursor - len(batch)):
                            line = f"id: {idx}\ndata: {json.dumps(ev)}\n\n"
                            self.wfile.write(line.encode("utf-8"))
                        self.wfile.flush()
                        cursor = new_cursor
                    else:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    if status in {"completed", "failed"} and cursor >= new_cursor:
                        # Keep stream open briefly or send idle ping; client can stay connected
                        time.sleep(0.5)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            return

        # Fallback 404
        mime, _ = mimetypes.guess_type(path)
        if mime:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        server: MarketScoutWebServer = self.server  # type: ignore[assignment]
        path = urlparse(self.path).path

        if path not in {"/api/run", "/api/doctor/search"}:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            return
        if path == "/api/doctor/search" and self.headers.get_content_type() != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Use application/json for live diagnostics"})
            return

        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        cfg = server.current_config()
        wf_mode = str(payload.get("workflow_mode") or "").strip().lower().replace("-", "_")
        try:
            cfg.acp.select_for_run(
                provider=str(payload.get("scout_provider") or "").strip(),
                model=str(payload.get("acp_model") or "").strip(),
                mode=wf_mode if wf_mode in {"hybrid", "all_acp", "direct"} else "",
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if path == "/api/doctor/search" or cfg.acp.uses_acp_for("scout"):
            if not self._allow_agy(cfg):
                return
            if cfg.acp.get_effective_provider() == "agy" and self.headers.get_content_type() != "application/json":
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Use application/json for Antigravity requests."})
                return
        if path == "/api/doctor/search":
            self._send_json(HTTPStatus.OK, run_diagnostics(cfg, check_search=True))
            return

        niche = str(payload.get("niche") or "").strip()
        if niche:
            cfg.market.niche = niche
            if not payload.get("competitors"):
                cfg.market.competitors = []

        competitors_raw = payload.get("competitors")
        if isinstance(competitors_raw, str) and competitors_raw.strip():
            cfg.market.competitors = [c.strip() for c in competitors_raw.split(",") if c.strip()]
        elif isinstance(competitors_raw, list) and competitors_raw:
            cfg.market.competitors = [str(c).strip() for c in competitors_raw if str(c).strip()]

        if payload.get("geography"):
            cfg.market.geography = str(payload["geography"]).strip()
        if payload.get("platform"):
            cfg.market.platform = str(payload["platform"]).strip()

        try:
            job_id = server.run_manager.start_run(cfg)
            self._send_json(
                HTTPStatus.ACCEPTED,
                {
                    "job_id": job_id,
                    "status": "running",
                    "workflow_mode": cfg.acp.get_effective_workflow_mode(),
                    "scout_provider": cfg.acp.get_effective_provider(),
                },
            )
        except RuntimeError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})


def launch_web_ui(
    config_path: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Launch the local Market Scout web dashboard server."""
    cfg = load_config(config_path)
    server = MarketScoutWebServer((host, port), config_path=config_path, base_config=cfg)
    actual_host, actual_port = server.server_address
    url = f"http://{actual_host}:{actual_port}"

    console.print(Panel(
        f"[bold green]Market Scout Web Dashboard is running![/bold green]\n"
        f"URL           : [bold cyan underline]{url}[/bold cyan underline]\n"
        f"Workflow Mode : [yellow]{cfg.acp.get_effective_workflow_mode().upper()}[/yellow]\n"
        f"Reports Dir   : [dim]{Path(cfg.output.reports_dir).resolve()}[/dim]\n"
        f"Press [bold]Ctrl+C[/bold] to stop the server.",
        title="🌐 Market Scout Web UI",
        border_style="cyan",
    ))

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down Market Scout Web UI...[/yellow]")
    finally:
        server.shutdown()
        server.server_close()
