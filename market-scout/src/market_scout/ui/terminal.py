"""Upgraded Rich Terminal UI components for live pipeline tracking, history, and doctor."""

from __future__ import annotations

import collections
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..config import AppConfig


class TerminalDashboard:
    """Rich live terminal dashboard with clean non-TTY fallback for cronjob logs."""

    _STAGE_ORDER = ("scout", "validator", "analyst", "critic", "compile")
    _STAGE_LABELS = {
        "scout": "1. The Scout",
        "validator": "2. Validator",
        "analyst": "3. The Analyst",
        "critic": "4. The Critic",
        "compile": "5. Final Compile",
    }

    def __init__(self, console: Console, config: AppConfig, is_interactive: Optional[bool] = None):
        self.console = console
        self.config = config
        self.is_interactive = console.is_terminal if is_interactive is None else is_interactive
        self.start_ts = time.monotonic()
        self.run_uuid = ""
        self.workflow_mode = config.acp.get_effective_workflow_mode()
        self.live: Optional[Live] = None
        self.revisions_count = 0
        self.audit_score: Optional[int] = None
        self.websearch_count = 0
        self.webfetch_count = 0
        self.stages: Dict[str, Dict[str, Any]] = {
            name: {
                "status": "PENDING",
                "detail": "Waiting in queue",
                "started_at": None,
                "elapsed": None,
            }
            for name in self._STAGE_ORDER
        }
        self.activity: Deque[tuple[str, str, str]] = collections.deque(maxlen=10)

    def start(self, run_uuid: str = "") -> None:
        self.run_uuid = run_uuid
        self.start_ts = time.monotonic()
        if self.is_interactive:
            self.live = Live(
                self._render(),
                console=self.console,
                refresh_per_second=4,
                transient=False,
            )
            self.live.start()
        else:
            self._print_plain_banner()

    def stop(self) -> None:
        if self.live is not None:
            try:
                self.live.update(self._render(), refresh=True)
                self.live.stop()
            finally:
                self.live = None

    def _print_plain_banner(self) -> None:
        self.console.print(Panel(
            f"[bold cyan]Market Scout Autonomous Research Cycle[/bold cyan]\n"
            f"Run ID: [dim]{self.run_uuid}[/dim]\n"
            f"Niche: [yellow]{self.config.market.niche}[/yellow] | "
            f"Geo: [cyan]{self.config.market.geography}[/cyan] | "
            f"Platform: [magenta]{self.config.market.platform.upper()}[/magenta]\n"
            f"Workflow Mode: [bold green]{self.workflow_mode.upper()}[/bold green]",
            title="🚀 Market Scout",
            border_style="cyan",
        ))

    def _push_activity(self, badge: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.activity.append((ts, badge, message))

    def handle_event(self, event: Dict[str, Any]) -> None:
        ev_type = event.get("type", "log")
        stage = event.get("stage", "")
        msg = str(event.get("message", "")).strip()
        data = event.get("data") or {}
        now = time.monotonic()

        if ev_type == "pipeline_start":
            self.run_uuid = str(data.get("run_uuid", self.run_uuid))
            self.workflow_mode = str(data.get("workflow_mode", self.workflow_mode))
            self._push_activity("INIT", f"Started {self.workflow_mode.upper()} pipeline")

        elif ev_type == "stage_start" and stage in self.stages:
            st = self.stages[stage]
            st["status"] = "REVISING" if data.get("revision") else "RUNNING"
            st["detail"] = msg or "Executing..."
            st["started_at"] = now
            st["elapsed"] = None
            self._push_activity("STAGE", f"{self._STAGE_LABELS[stage]}: {st['detail']}")

        elif ev_type == "stage_complete" and stage in self.stages:
            st = self.stages[stage]
            if st["started_at"] is not None:
                st["elapsed"] = round(now - st["started_at"], 1)
            st["status"] = "FALLBACK" if data.get("fallback_from") else "DONE"
            st["detail"] = msg or "Completed"
            self._push_activity("DONE", f"{self._STAGE_LABELS[stage]}: {st['detail']}")

        elif ev_type == "tool_call":
            kind = str(data.get("kind") or "").lower()
            title = str(data.get("title") or msg)
            status = str(data.get("status") or "")
            if "fetch" in kind or "webfetch" in title.lower():
                badge = "WEBFETCH"
                if status in {"in_progress", "pending", "running"} or not status:
                    self.webfetch_count += 1
            else:
                badge = "WEBSEARCH"
                if status in {"in_progress", "pending", "running"} or not status:
                    self.websearch_count += 1
            if stage == "scout":
                self.stages["scout"]["detail"] = (
                    f"websearch: {self.websearch_count} | webfetch: {self.webfetch_count}"
                )
            self._push_activity(badge, title[:110])

        elif ev_type == "audit_result":
            self.audit_score = data.get("score")
            approved = data.get("approved")
            iteration = data.get("iteration", 1)
            if not approved and iteration == 1:
                self.revisions_count += 1
            badge = "PASS" if approved else "REVISE"
            self._push_activity(badge, f"Critic score {self.audit_score}/10 — {msg[:95]}")

        elif ev_type == "warning":
            self._push_activity("WARN", msg[:115])

        elif ev_type == "pipeline_error" and stage in self.stages:
            self.stages[stage]["status"] = "FAILED"
            self.stages[stage]["detail"] = msg[:80]
            self._push_activity("ERROR", msg[:115])

        elif ev_type == "log" and msg:
            self._push_activity("INFO", msg[:115])

        if self.live is not None:
            self.live.update(self._render(), refresh=True)
        elif not self.is_interactive and ev_type in {"stage_start", "stage_complete", "tool_call", "audit_result", "warning", "pipeline_error"}:
            self.console.print(f"[dim]{datetime.now().strftime('%H:%M:%S')}[/dim] [{ev_type.upper()}] {msg}")

    def _stage_engine_summary(self) -> str:
        acp = self.config.acp
        scout_src = (
            f"{acp.get_provider_label()} ({acp.get_model_for_role('scout') or 'default'})"
            if acp.uses_acp_for("scout")
            else f"SearchTool ({self.config.search.get_effective_engine()})"
        )
        analyst_src = (
            f"{acp.get_provider_label()} ({acp.get_model_for_role('analyst') or 'default'})"
            if acp.uses_acp_for("analyst")
            else self.config.llm.get_model_for_agent("analyst")
        )
        critic_src = (
            f"{acp.get_provider_label()} ({acp.get_model_for_role('critic') or 'default'})"
            if acp.uses_acp_for("critic")
            else self.config.llm.get_model_for_agent("critic")
        )
        return f"Scout: [cyan]{scout_src}[/cyan] | Analyst: [blue]{analyst_src}[/blue] | Critic: [magenta]{critic_src}[/magenta]"

    def _render(self) -> Group:
        elapsed_total = round(time.monotonic() - self.start_ts, 1)
        comps = ", ".join(self.config.market.competitors) if self.config.market.competitors else "Auto-Discover"

        header = Panel(
            f"[bold white]{self.config.market.niche}[/bold white]   "
            f"[dim]|[/dim] Geo: [cyan]{self.config.market.geography}[/cyan]   "
            f"[dim]|[/dim] Platform: [magenta]{self.config.market.platform.upper()}[/magenta]   "
            f"[dim]|[/dim] Mode: [bold green]{self.workflow_mode.upper()}[/bold green]   "
            f"[dim]|[/dim] Elapsed: [yellow]{elapsed_total:.1f}s[/yellow]\n"
            f"[dim]Competitors:[/dim] {comps}\n"
            f"{self._stage_engine_summary()}",
            title="🛰️  Market Scout Live Mission Control",
            border_style="cyan",
        )

        stage_table = Table(expand=True, box=None, padding=(0, 1))
        stage_table.add_column("Stage", style="bold white", width=18)
        stage_table.add_column("Status", width=12)
        stage_table.add_column("Time", width=9, justify="right")
        stage_table.add_column("Live Progress", style="dim")

        badge_styles = {
            "PENDING": "[dim]PENDING[/dim]",
            "RUNNING": "[bold yellow]RUNNING ●[/bold yellow]",
            "REVISING": "[bold orange1]REVISING ↻[/bold orange1]",
            "DONE": "[bold green]DONE ✓[/bold green]",
            "FALLBACK": "[bold yellow]FALLBACK ![/bold yellow]",
            "FAILED": "[bold red]FAILED ✗[/bold red]",
        }

        now = time.monotonic()
        for name in self._STAGE_ORDER:
            st = self.stages[name]
            if st["elapsed"] is not None:
                t_str = f"{st['elapsed']:.1f}s"
            elif st["started_at"] is not None and st["status"] in {"RUNNING", "REVISING"}:
                t_str = f"{now - st['started_at']:.1f}s"
            else:
                t_str = "-"
            stage_table.add_row(
                self._STAGE_LABELS[name],
                badge_styles.get(st["status"], st["status"]),
                t_str,
                st["detail"],
            )

        stages_panel = Panel(stage_table, title="⚙️  Workflow Stages", border_style="blue")

        feed_lines = []
        pill_colors = {
            "WEBSEARCH": "cyan",
            "WEBFETCH": "green",
            "STAGE": "blue",
            "DONE": "green",
            "PASS": "bold green",
            "REVISE": "yellow",
            "WARN": "yellow",
            "ERROR": "bold red",
            "INIT": "magenta",
            "INFO": "dim",
        }
        if not self.activity:
            feed_lines.append("[dim]Initializing mission telemetry...[/dim]")
        else:
            for ts, badge, msg in self.activity:
                color = pill_colors.get(badge, "white")
                feed_lines.append(f"[dim]{ts}[/dim] [{color}]{badge:<9}[/{color}] {Text(msg).plain}")

        feed_panel = Panel(
            "\n".join(feed_lines),
            title=f"📡 Live Activity & Tool Stream (Audit: {self.audit_score or '-'}/10 | Rev: {self.revisions_count})",
            border_style="magenta",
        )

        return Group(header, stages_panel, feed_panel)

    def render_completion(self, data: Dict[str, Any]) -> None:
        score = int(data.get("audit_score", 0))
        filled = max(0, min(10, score))
        bar = "█" * filled + "░" * (10 - filled)
        prompt_tok = int(data.get("tokens_prompt", 0))
        comp_tok = int(data.get("tokens_completion", 0))
        meta = data.get("search_meta") or {}
        engine = meta.get("engine_used", "-")
        duration = float(data.get("duration_seconds", 0.0))

        self.console.print(Panel(
            f"✅ [bold green]Research Cycle Completed![/bold green]\n"
            f"Workflow Mode : [cyan]{str(data.get('workflow_mode', self.workflow_mode)).upper()}[/cyan] "
            f"(Scout Engine: [yellow]{engine}[/yellow])\n"
            f"Audit Score   : [bold yellow]{score}/10[/bold yellow] [{bar}] "
            f"(Revisions: {data.get('revisions_count', 0)})\n"
            f"Live Signals  : {meta.get('successful_queries', 0)}/{meta.get('total_queries_attempted', 0)} calls "
            f"| Duration: [cyan]{duration:.1f}s[/cyan]\n"
            f"Direct Tokens : [dim]{prompt_tok + comp_tok:,} ({prompt_tok:,} in / {comp_tok:,} out)[/dim]\n"
            f"Report Saved  : [bold underline]{data.get('report_path', '')}[/bold underline]",
            title="🏁 Mission Summary",
            border_style="green",
        ))

    def render_error(self, data: Dict[str, Any]) -> None:
        self.console.print(Panel(
            f"❌ [bold red]Pipeline Failed![/bold red]\n"
            f"Run UUID  : [dim]{data.get('run_uuid', '')}[/dim]\n"
            f"Crash Log : [bold underline]{data.get('crash_path', '')}[/bold underline]\n"
            f"Error     : {data.get('error', '')}",
            title="💥 Failure Report",
            border_style="red",
        ))


def render_history_view(console: Console, runs: List[Dict[str, Any]], stats: Dict[str, Any]) -> None:
    """Render upgraded KPI header + execution history ledger table."""
    if not runs:
        console.print("[yellow]No historical research runs found in ledger.[/yellow]")
        return

    kpi_text = (
        f"[bold]Total Runs:[/bold] [cyan]{stats['total_runs']}[/cyan]   "
        f"[bold]Success Rate:[/bold] [green]{stats['success_rate']}%[/green]   "
        f"[bold]Avg Audit:[/bold] [yellow]{stats['avg_audit_score']}/10[/yellow]   "
        f"[bold]Avg Duration:[/bold] [blue]{stats['avg_duration_seconds']}s[/blue]   "
        f"[bold]Total Tokens:[/bold] [magenta]{stats['total_tokens']:,}[/magenta]"
    )
    console.print(Panel(kpi_text, title="📈 Market Scout KPIs", border_style="cyan"))

    table = Table(title=f"📊 Execution Ledger (Last {len(runs)} Runs)", expand=True)
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Started", style="white", no_wrap=True)
    table.add_column("Niche", style="white", min_width=12, max_width=24, overflow="ellipsis")
    table.add_column("Mode", style="cyan", no_wrap=True)
    table.add_column("Engine", style="blue", no_wrap=True)
    table.add_column("Status", style="bold", no_wrap=True)
    table.add_column("Score", style="yellow", no_wrap=True)
    table.add_column("Calls", style="cyan", no_wrap=True)
    table.add_column("Sources", style="green", no_wrap=True)
    table.add_column("Time", style="dim", no_wrap=True)
    table.add_column("Tokens", style="magenta", no_wrap=True)
    table.add_column("Report", style="green", min_width=14, max_width=28, overflow="ellipsis")

    for r in runs:
        status_style = "green" if r["status"] == "SUCCESS" else ("red" if r["status"] == "FAILED" else "yellow")
        status_text = f"[{status_style}]{r['status']}[/{status_style}]"
        score_text = f"{r['audit_score']}/10" if r["status"] == "SUCCESS" else "-"
        queries_text = f"{r['queries_successful']}/{r['queries_attempted']}"
        sources_text = "-" if r.get("source_total") is None else f"{r['source_matched']}/{r['source_total']}"
        dur = float(r.get("duration_seconds") or 0.0)
        time_text = f"{dur:.1f}s" if dur > 0 else f"{r['total_delay_seconds']:.1f}s"
        tokens_text = f"{r['total_tokens']:,}" if r["total_tokens"] else "-"
        filename = (
            Path(r["report_path"]).name
            if r["report_path"]
            else (r["error_message"][:22] if r["error_message"] else "-")
        )
        mode_text = str(r.get("workflow_mode") or "direct").upper()
        engine_text = str(r.get("search_engine") or "-")

        table.add_row(
            str(r["id"]),
            r["started_at"].replace("T", " ")[:16],
            str(r.get("niche", ""))[:24],
            mode_text,
            engine_text[:12],
            status_text,
            score_text,
            queries_text,
            sources_text,
            time_text,
            tokens_text,
            filename,
        )

    console.print(table)


def render_doctor_view(console: Console, report: Dict[str, Any]) -> None:
    """Render upgraded system diagnostics table including OpenCode ACP capabilities."""
    acp_probe = report.get("acp_probe") or {}
    mode = str(report.get("workflow_mode", "hybrid")).upper()
    if acp_probe.get("available"):
        detail = f"{acp_probe.get('agent_name', 'ACP')} v{acp_probe.get('agent_version', '?')}"
        if acp_probe.get("transport") != "cli":
            detail += f", {len(acp_probe.get('available_models') or [])} models"
        acp_summary = f"[green]ONLINE[/green] ({detail})"
    else:
        acp_summary = f"[red]OFFLINE[/red] ({acp_probe.get('error', 'not found')})"

    console.print(Panel(
        f"[bold cyan]Market Scout System Diagnostic & Health Check[/bold cyan]\n"
        f"Active Workflow Mode: [bold yellow]{mode}[/bold yellow]   |   {acp_probe.get('provider_label', 'ACP')}: {acp_summary}",
        border_style="cyan",
    ))

    table = Table(title="Subsystem Health Report")
    table.add_column("Subsystem", style="white")
    table.add_column("Status Details", style="dim")
    table.add_column("Result", style="bold", width=8)

    badges = {
        "pass": "[bold green]PASS[/bold green]",
        "info": "[bold cyan]INFO[/bold cyan]",
        "warn": "[bold yellow]WARN[/bold yellow]",
        "fail": "[bold red]FAIL[/bold red]",
    }

    for chk in report.get("checks", []):
        level = chk.get("level") or ("pass" if chk.get("passed") else "fail")
        table.add_row(chk["name"], chk["detail"], badges.get(level, "[bold]OK[/bold]"))

    console.print(table)

    recs = report.get("recommendations") or []
    if recs:
        rec_lines = "\n".join(f"• {r}" for r in recs)
        console.print(Panel(rec_lines, title="💡 Recommended Actions", border_style="yellow"))

    if report.get("all_passed"):
        console.print("\n[bold green]✓ All required systems operational! Market Scout is ready.[/bold green]\n")
    else:
        console.print("\n[bold red]✗ Some required checks failed. Review details above.[/bold red]\n")
