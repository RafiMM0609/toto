"""Enterprise orchestration pipeline with Direct API + Exa/Tavily, source validation, locking, and audit ledger."""

import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx
from rich.console import Console

from .agents.analyst import AnalystAgent
from .agents.critic import CriticAgent
from .agents.lead_scout import LeadScoutAgent
from .agents.scout import ScoutAgent
from .agents.validator import evidence_appendix, evidence_counts, validate_scout_packet
from .config import AppConfig
from .db.ledger import ResearchLedger
from .llm.client import UniversalLLMClient
from .ui.terminal import TerminalDashboard
from .utils.lock import ProcessLock

console = Console()


class MarketScoutPipeline:
    """Enterprise-grade 5-stage orchestration pipeline (Scout -> Validator -> Analyst <-> Critic -> Compile)."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.llm_client = UniversalLLMClient(config.llm)
        self.ledger = ResearchLedger(reports_dir=Path(config.output.reports_dir))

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
        self.lead_scout = LeadScoutAgent(
            market_cfg=config.market,
            llm_cfg=config.llm,
            search_cfg=config.search,
            llm_client=self.llm_client,
        )

    def run(
        self,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        quiet_console: bool = False,
    ) -> Path:
        """
        Execute full research cycle protected by OS-level file lock,
        recording full telemetry and provenance into SQLite ledger.
        """
        with ProcessLock():
            return self._execute_cycle(event_callback=event_callback, quiet_console=quiet_console)

    def _execute_cycle(
        self,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        quiet_console: bool = False,
    ) -> Path:
        run_uuid = str(uuid.uuid4())
        t_start = time.monotonic()
        workflow_mode = "clients" if (self.config.market.mode or "market").strip().lower() == "clients" else "direct"
        reports_dir = Path(self.config.output.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        safe_niche = "".join(c if c.isalnum() else "_" for c in self.config.market.niche.lower())[:30]

        dashboard: Optional[TerminalDashboard] = None
        if not quiet_console and event_callback is None:
            dashboard = TerminalDashboard(console=console, config=self.config)
            dashboard.start(run_uuid=run_uuid)

        active_stage = ""

        def emit(
            ev_type: str,
            stage: str = "",
            message: str = "",
            data: Optional[Dict[str, Any]] = None,
        ) -> None:
            nonlocal active_stage
            if ev_type == "stage_start":
                active_stage = stage
            elif ev_type == "stage_complete" and stage == active_stage:
                active_stage = ""
            payload: Dict[str, Any] = {
                "type": ev_type,
                "stage": stage,
                "message": message,
                "timestamp": datetime.now().isoformat(),
                "data": data or {},
            }
            if ev_type in {"stage_start", "stage_complete", "tool_call", "audit_result", "warning", "pipeline_error"}:
                self.ledger.log_provider_progress(run_uuid, payload)
            if dashboard is not None:
                dashboard.handle_event(payload)
            if event_callback is not None:
                event_callback(payload)

        def relay_agent_event(ev: Dict[str, Any]) -> None:
            emit(
                ev_type=str(ev.get("type", "log")),
                stage=str(ev.get("stage", "scout")),
                message=str(ev.get("message", "")),
                data=ev.get("data") or {},
            )

        self.ledger.log_start(
            run_uuid=run_uuid,
            niche=self.config.market.niche,
            workflow_mode=workflow_mode,
            scout_provider=None,
        )

        emit(
            "pipeline_start",
            message=f"Starting DIRECT research pipeline for '{self.config.market.niche}'",
            data={
                "run_uuid": run_uuid,
                "niche": self.config.market.niche,
                "geography": self.config.market.geography,
                "platform": self.config.market.platform,
                "workflow_mode": workflow_mode,
            },
        )

        completion_data: Optional[Dict[str, Any]] = None
        error_data: Optional[Dict[str, Any]] = None

        try:
            if workflow_mode == "clients":
                # Client / Lead Scout Pipeline (Serper Maps + Exa/Tavily -> Verify -> Qualify -> Compile)
                emit("stage_start", stage="scout", message="Discovering prospective clients via Maps & Web Search")
                candidates, search_meta = self.lead_scout.discover_candidates(event_callback=relay_agent_event)
                emit(
                    "stage_complete",
                    stage="scout",
                    message=(
                        f"{len(candidates)} candidates found "
                        f"({search_meta.get('successful_queries', 0)}/{search_meta.get('total_queries_attempted', 0)} "
                        f"calls via {search_meta.get('engine_used', 'unknown')})"
                    ),
                    data=search_meta,
                )

                emit("stage_start", stage="validator", message="Verifying business URLs and extracting public contacts")
                enriched, source_total, source_matched = self.lead_scout.verify_and_enrich(
                    candidates,
                    event_callback=relay_agent_event,
                )
                emit(
                    "stage_complete",
                    stage="validator",
                    message=f"{source_matched}/{source_total} prospects verified with live web/Maps data",
                    data={"source_total": source_total, "source_matched": source_matched, "coverage": []},
                )

                emit("stage_start", stage="analyst", message="Scoring ICP fit and drafting personalized outreach")
                leads = self.lead_scout.qualify_and_draft_outreach(enriched)
                emit(
                    "stage_complete",
                    stage="analyst",
                    message=f"Qualified {len(leads)} prospective clients",
                    data={"leads_count": len(leads)},
                )

                emit("stage_start", stage="critic", message="Auditing lead quality and contact completeness")
                final_report, audit_score = self.lead_scout.compile_report(
                    leads=leads,
                    search_meta=search_meta,
                    verified_count=source_matched,
                    total_count=source_total,
                )
                revisions_count = 0
                emit(
                    "audit_result",
                    stage="critic",
                    message=f"Verified {source_matched}/{source_total} sources across {len(leads)} qualified leads",
                    data={"iteration": 1, "score": audit_score, "approved": True},
                )
                emit(
                    "stage_complete",
                    stage="critic",
                    message=f"Approved ({audit_score}/10)",
                    data={"score": audit_score, "approved": True},
                )

                emit("stage_start", stage="compile", message="Saving Client Lead Scout report & CSV dataset")
                report_filename = f"{date_str}_leads_{safe_niche}.md"
                report_path = reports_dir / report_filename
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(final_report)
            else:
                # Step 1: Scout Deep Intelligence Gathering (Direct Agentic Exa/Tavily or SearchTool)
                scout_engine_label = f"SearchTool ({self.config.search.get_effective_engine()})"
                emit("stage_start", stage="scout", message=f"Running via {scout_engine_label}")

                scout_packet, search_meta = self.scout.run(event_callback=relay_agent_event)

                if not search_meta.get("is_live_data"):
                    emit("warning", stage="scout", message="Live web research returned 0 verified calls; provenance flagged.")

                emit(
                    "stage_complete",
                    stage="scout",
                    message=(
                        f"{search_meta.get('successful_queries', 0)}/{search_meta.get('total_queries_attempted', 0)} "
                        f"calls via {search_meta.get('engine_used', 'unknown')}"
                    ),
                    data=search_meta,
                )

                emit("stage_start", stage="validator", message="Checking source excerpts against public pages")
                engine = str(search_meta.get("engine_used", "unknown"))
                scout_packet, evidence = validate_scout_packet(
                    scout_packet, engine, live_data=bool(search_meta.get("is_live_data")),
                )
                source_total, source_matched = evidence_counts(evidence)
                matched_competitors = {row["competitor"].casefold() for row in evidence if row["status"] == "excerpt matched"}
                coverage = [
                    {"competitor": name, "matched": name.casefold() in matched_competitors}
                    for name in search_meta.get("competitors", self.config.market.competitors)
                ]
                emit(
                    "stage_complete", stage="validator",
                    message=f"{source_matched}/{source_total} unique sources had matching excerpts",
                    data={"source_total": source_total, "source_matched": source_matched, "coverage": coverage},
                )

                # Step 2 & 3: Analyst Synthesis + Critic Active Quality Gate Loop
                max_revisions = 2
                current_draft = ""
                critique_feedback = None
                audit_score = 7
                critique_notes = "Initial review"
                revisions_count = 0

                for iteration in range(1, max_revisions + 1):
                    is_rev = iteration > 1
                    emit(
                        "stage_start",
                        stage="analyst",
                        message=f"Synthesizing strategic matrices (Revision {iteration - 1})" if is_rev else "Synthesizing strategic matrices",
                        data={"iteration": iteration, "revision": is_rev},
                    )
                    current_draft = self.analyst.run(
                        scout_packet=scout_packet,
                        critique_feedback=critique_feedback,
                    )
                    emit(
                        "stage_complete",
                        stage="analyst",
                        message=f"Draft generated ({len(current_draft):,} chars)",
                        data={"iteration": iteration, "chars": len(current_draft)},
                    )

                    emit(
                        "stage_start",
                        stage="critic",
                        message=f"Auditing draft against quality rubric (Pass {iteration}/{max_revisions})",
                        data={"iteration": iteration},
                    )
                    eval_res = self.critic.evaluate_draft(
                        scout_packet=scout_packet,
                        analyst_report=current_draft,
                    )

                    audit_score = int(eval_res.get("score", 7))
                    critique_notes = str(eval_res.get("critique", ""))
                    is_approved = bool(eval_res.get("approved", audit_score >= 7))
                    parse_fallback = bool(eval_res.get("parse_fallback", False))

                    emit(
                        "audit_result",
                        stage="critic",
                        message=critique_notes,
                        data={
                            "iteration": iteration,
                            "score": audit_score,
                            "approved": is_approved,
                            "critique": critique_notes,
                            "parse_fallback": parse_fallback,
                        },
                    )

                    if is_approved or iteration == max_revisions:
                        emit(
                            "stage_complete",
                            stage="critic",
                            message=f"Approved ({audit_score}/10)" if is_approved else f"Finalized after max revisions ({audit_score}/10)",
                            data={"score": audit_score, "approved": is_approved},
                        )
                        break
                    else:
                        revisions_count += 1
                        emit(
                            "warning",
                            stage="critic",
                            message=f"Draft scored {audit_score}/10 (< 7); triggering Analyst revision {iteration}...",
                        )
                        critique_feedback = critique_notes

                # Step 4: Final Executive Compilation
                emit("stage_start", stage="compile", message="Compiling Executive Intelligence Report & ICE Plan")
                final_report = self.critic.compile_final_report(
                    scout_packet=scout_packet,
                    analyst_report=current_draft,
                    audit_score=audit_score,
                    critique_notes=critique_notes,
                    search_metadata=search_meta,
                )
                final_report = final_report.rstrip() + evidence_appendix(evidence) + "\n"

                report_filename = f"{date_str}_{safe_niche}.md"
                report_path = reports_dir / report_filename
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(final_report)

            duration_seconds = round(time.monotonic() - t_start, 2)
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
                search_engine=str(search_meta.get("engine_used", "")),
                duration_seconds=duration_seconds,
                source_total=source_total,
                source_matched=source_matched,
            )

            emit("stage_complete", stage="compile", message=f"Saved {report_filename}")

            if self.config.output.webhook.enabled and self.config.output.webhook.url:
                self._send_webhook_notification(report_path, final_report, emit=emit)

            completion_data = {
                "run_uuid": run_uuid,
                "report_path": str(report_path.resolve()),
                "report_filename": report_filename,
                "audit_score": audit_score,
                "revisions_count": revisions_count,
                "tokens_prompt": prompt_tok,
                "tokens_completion": comp_tok,
                "duration_seconds": duration_seconds,
                "workflow_mode": workflow_mode,
                "search_meta": search_meta,
            }
            emit(
                "pipeline_complete",
                stage="compile",
                message=f"Completed in {duration_seconds:.1f}s (Score: {audit_score}/10)",
                data=completion_data,
            )
            return report_path

        except Exception as e:
            duration_seconds = round(time.monotonic() - t_start, 2)
            self.ledger.log_failure(
                run_uuid=run_uuid,
                error_message=str(e),
                duration_seconds=duration_seconds,
            )
            crash_filename = f"CRASH_{date_str}_{safe_niche}.log"
            crash_path = reports_dir / crash_filename
            error_dump = (
                "CRONJOB FAILURE REPORT\n"
                f"Timestamp: {datetime.now().isoformat()}\n"
                f"Run UUID: {run_uuid}\n"
                f"Workflow Mode: {workflow_mode}\n"
                f"Niche: {self.config.market.niche}\n"
                f"Error: {str(e)}\n\n"
                f"TRACEBACK:\n{traceback.format_exc()}"
            )
            with open(crash_path, "w", encoding="utf-8") as f:
                f.write(error_dump)

            error_data = {
                "run_uuid": run_uuid,
                "error": str(e),
                "crash_path": str(crash_path.resolve()),
                "duration_seconds": duration_seconds,
            }
            emit("pipeline_error", stage=active_stage, message=str(e), data=error_data)
            raise e
        finally:
            if dashboard is not None:
                dashboard.stop()
                if completion_data is not None:
                    dashboard.render_completion(completion_data)
                elif error_data is not None:
                    dashboard.render_error(error_data)

    def _send_webhook_notification(
        self,
        report_path: Path,
        content: str,
        emit: Optional[Callable[..., None]] = None,
    ) -> None:
        """Send notification summary to configured webhook (Discord, Slack, or generic)."""
        url = self.config.output.webhook.url
        try:
            summary_preview = content[:1500] + "\n\n*(Full report available on server)*"
            payload = {
                "content": (
                    f"🚨 **Market Scout New Intelligence Report Available!**\n"
                    f"Niche: {self.config.market.niche}\nFile: `{report_path.name}`\n\n{summary_preview}"
                ),
                "text": f"Market Scout: New Report for {self.config.market.niche} ({report_path.name})",
            }
            with httpx.Client(timeout=10.0) as client:
                res = client.post(url, json=payload)
                res.raise_for_status()
            if emit:
                emit("log", stage="compile", message="Webhook notification dispatched.")
        except Exception as e:
            if emit:
                emit("warning", stage="compile", message=f"Failed to dispatch webhook: {e}")
