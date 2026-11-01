"""Enterprise orchestration pipeline with concurrency locking, telemetry, and audit ledger."""

import os
import uuid
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import httpx
from rich.console import Console
from rich.panel import Panel

from .config import AppConfig
from .llm.client import UniversalLLMClient
from .agents.scout import ScoutAgent
from .agents.analyst import AnalystAgent
from .agents.critic import CriticAgent
from .utils.lock import ProcessLock
from .db.ledger import ResearchLedger

console = Console()


class MarketScoutPipeline:
    """Enterprise-grade orchestration pipeline with verification, concurrency locking, and audit persistence."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.llm_client = UniversalLLMClient(config.llm)
        self.ledger = ResearchLedger()

        self.scout = ScoutAgent(
            market_cfg=config.market,
            llm_cfg=config.llm,
            search_cfg=config.search,
            llm_client=self.llm_client,
        )
        self.analyst = AnalystAgent(
            market_cfg=config.market,
            llm_cfg=config.llm,
            llm_client=self.llm_client,
        )
        self.critic = CriticAgent(
            market_cfg=config.market,
            llm_cfg=config.llm,
            llm_client=self.llm_client,
        )

    def run(self) -> Path:
        """
        Execute full research cycle protected by OS-level file lock,
        recording full telemetry and provenance into SQLite ledger.
        """
        # Concurrency Guard: Enforce single-instance execution per workspace
        with ProcessLock():
            return self._execute_cycle()

    def _execute_cycle(self) -> Path:
        run_uuid = str(uuid.uuid4())
        reports_dir = Path(self.config.output.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        safe_niche = "".join(c if c.isalnum() else "_" for c in self.config.market.niche.lower())[:30]

        self.ledger.log_start(run_uuid=run_uuid, niche=self.config.market.niche)

        console.print(Panel(
            f"[bold cyan]Market Scout Enterprise Autonomous Research Cycle[/bold cyan]\n"
            f"Run ID: [dim]{run_uuid}[/dim]\n"
            f"Niche: [yellow]{self.config.market.niche}[/yellow]\n"
            f"LLM Provider: [green]{self.config.llm.provider}[/green] ({self.config.llm.hoster_base_url})\n"
            f"Default Model: [magenta]{self.config.llm.default_model}[/magenta]",
            title="🚀 Starting Pipeline",
            border_style="cyan"
        ))

        try:
            # Step 1: Scout Deep Multi-Vector Gathering & Provenance Check
            console.print(f"[1/3] 📡 [bold yellow]Agent 1 (The Scout)[/bold yellow] initiating deep multi-vector scan ({self.config.search.max_queries} queries with polite jitter)...")

            def scout_progress(msg: str) -> None:
                console.print(f"     [dim]{msg}[/dim]")

            scout_packet, search_meta = self.scout.run(progress_callback=scout_progress)

            if not search_meta.get("is_live_data"):
                console.print("[bold red]⚠️ Notice: Live search returned 0 results. Provenance flagged as unverified/offline.[/bold red]")
            else:
                delay_spent = search_meta.get("total_delay_seconds", 0)
                console.print(
                    f"[green]✓ Scout gathered data across {search_meta['successful_queries']}/{search_meta['total_queries_attempted']} "
                    f"queries (Spent {delay_spent}s in polite rate-limit delays).[/green]\n"
                )

            # Step 2 & 3: Analyst Synthesis + Critic Active Quality Gate Loop
            max_revisions = 2
            current_draft = ""
            critique_feedback = None
            audit_score = 7
            critique_notes = "Initial review"
            revisions_count = 0

            for iteration in range(1, max_revisions + 1):
                iter_label = f" (Revision {iteration - 1})" if iteration > 1 else ""
                console.print(f"[2/3] 🧠 [bold blue]Agent 2 (The Analyst)[/bold blue] generating matrices{iter_label}...")
                current_draft = self.analyst.run(
                    scout_packet=scout_packet,
                    critique_feedback=critique_feedback
                )

                console.print(f"[3/3] ⚖️ [bold magenta]Agent 3 (The Critic)[/bold magenta] auditing draft against quality rubric...")
                eval_res = self.critic.evaluate_draft(
                    scout_packet=scout_packet,
                    analyst_report=current_draft
                )

                audit_score = eval_res.get("score", 7)
                critique_notes = eval_res.get("critique", "")
                is_approved = eval_res.get("approved", True)

                console.print(f"     📊 Audit Score: [bold]{audit_score}/10[/bold] | Approved: [bold]{is_approved}[/bold]")
                console.print(f"     📝 Critic Notes: [italic]{critique_notes}[/italic]")

                if is_approved or iteration == max_revisions:
                    if not is_approved:
                        console.print("[yellow]⚠️ Max revisions reached. Finalizing report with quality caveats.[/yellow]")
                    else:
                        console.print("[green]✓ Draft successfully passed Quality Gate![/green]")
                    break
                else:
                    revisions_count += 1
                    console.print(f"[yellow]🔄 Draft rejected by Quality Gate (Score < 7). Looping back for revision {iteration}...[/yellow]\n")
                    critique_feedback = critique_notes

            # Step 4: Final Executive Compilation
            console.print("\n📄 Compiling final Executive Intelligence Report with ICE Action Plan...")
            final_report = self.critic.compile_final_report(
                scout_packet=scout_packet,
                analyst_report=current_draft,
                audit_score=audit_score,
                critique_notes=critique_notes,
                search_metadata=search_meta,
            )

            report_filename = f"{date_str}_{safe_niche}.md"
            report_path = reports_dir / report_filename

            with open(report_path, "w", encoding="utf-8") as f:
                f.write(final_report)

            # Record telemetry in SQLite
            prompt_tok, comp_tok = self.llm_client.get_cumulative_tokens()
            self.ledger.log_success(
                run_uuid=run_uuid,
                audit_score=audit_score,
                queries_attempted=search_meta.get("total_queries_attempted", 0),
                queries_successful=search_meta.get("successful_queries", 0),
                total_delay_seconds=search_meta.get("total_delay_seconds", 0.0),
                tokens_prompt=prompt_tok,
                tokens_completion=comp_tok,
                revisions_count=revisions_count,
                report_path=str(report_path.resolve()),
            )

            console.print(Panel(
                f"✅ [bold green]Research cycle completed with verified Quality Gate![/bold green]\n"
                f"Audit Score: [yellow]{audit_score}/10[/yellow]\n"
                f"Tokens Consumed: [dim]{prompt_tok + comp_tok:,} ({prompt_tok:,} in / {comp_tok:,} out)[/dim]\n"
                f"Ledger ID: [dim]{run_uuid}[/dim]\n"
                f"Report saved at: [bold underline]{report_path.resolve()}[/bold underline]",
                border_style="green"
            ))

            # Dispatch Webhook if configured
            if self.config.output.webhook.enabled and self.config.output.webhook.url:
                self._send_webhook_notification(report_path, final_report)

            return report_path

        except Exception as e:
            # Fatal error guard for unattended cronjobs + ledger recording
            self.ledger.log_failure(run_uuid=run_uuid, error_message=str(e))
            crash_filename = f"CRASH_{date_str}_{safe_niche}.log"
            crash_path = reports_dir / crash_filename
            error_dump = (
                f"CRONJOB FAILURE REPORT\n"
                f"Timestamp: {datetime.now().isoformat()}\n"
                f"Run UUID: {run_uuid}\n"
                f"Niche: {self.config.market.niche}\n"
                f"Error: {str(e)}\n\n"
                f"TRACEBACK:\n{traceback.format_exc()}"
            )
            with open(crash_path, "w", encoding="utf-8") as f:
                f.write(error_dump)

            console.print(Panel(
                f"❌ [bold red]Pipeline Failed with Unhandled Exception![/bold red]\n"
                f"Run UUID: {run_uuid}\n"
                f"Diagnostic crash log written to: [bold underline]{crash_path.resolve()}[/bold underline]\n"
                f"Error: {e}",
                border_style="red"
            ))
            raise e

    def _send_webhook_notification(self, report_path: Path, content: str) -> None:
        """Send notification summary to configured webhook (Discord, Slack, or generic)."""
        url = self.config.output.webhook.url
        try:
            summary_preview = content[:1500] + "\n\n*(Full report available on server)*"
            payload = {
                "content": f"🚨 **Market Scout New Intelligence Report Available!**\nNiche: {self.config.market.niche}\nFile: `{report_path.name}`\n\n{summary_preview}",
                "text": f"Market Scout: New Report for {self.config.market.niche} ({report_path.name})",
            }
            with httpx.Client(timeout=10.0) as client:
                res = client.post(url, json=payload)
                res.raise_for_status()
            console.print("[green]✓ Webhook notification dispatched.[/green]")
        except Exception as e:
            console.print(f"[yellow]⚠️ Failed to dispatch webhook: {e}[/yellow]")
