"""Tests for contracts, Validator, Direct API pipeline, ProcessLock, and Web UI."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

from rich.console import Console

from market_scout.agents.critic import CriticAgent
from market_scout.agents.validator import _page_text, evidence_counts, validate_scout_packet
from market_scout.config import AppConfig, LLMConfig, MarketConfig, OutputConfig, SearchConfig, load_config
from market_scout.db.ledger import ResearchLedger
from market_scout.pipeline import MarketScoutPipeline
from market_scout.schemas.contracts import CriticEvaluationSchema, ICEActionItem, PainPointOpportunityItem
from market_scout.ui.terminal import TerminalDashboard, render_doctor_view, render_history_view
from market_scout.ui.web import MarketScoutWebServer, RunManager
from market_scout.utils.lock import ProcessLock


class TestConfigContractsAndLock(unittest.TestCase):
    def test_yaml_loads_opencode_go_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yml = Path(tmp) / "custom.yaml"
            yml.write_text(
                "market:\n  niche: 'Test Niche'\n"
                "llm:\n  provider: 'opencode-go'\n  api_key_env: 'OPENCODE_API_KEY'\n",
                encoding="utf-8",
            )
            cfg = load_config(str(yml))
            self.assertEqual(cfg.market.niche, "Test Niche")
            self.assertEqual(cfg.llm.provider, "opencode-go")

    def test_pydantic_contracts_validators(self) -> None:
        opp = PainPointOpportunityItem(pain_point="Billing opaque", severity=8, frequency=7, competitor_gap=9)
        self.assertEqual(opp.total_score, 50.4)

        ice = ICEActionItem(
            priority="P1",
            action_experiment="Publish pricing teardown",
            impact=8,
            confidence=7,
            ease=6,
            recommended_channel="X",
        )
        self.assertEqual(ice.ice_total, 336)

        ev_low = CriticEvaluationSchema.model_validate({"score": 6, "critique": "Needs sources"})
        self.assertFalse(ev_low.approved)
        ev_high = CriticEvaluationSchema.model_validate({"score": 8, "critique": "Strong"})
        self.assertTrue(ev_high.approved)

    def test_lock_survives_consecutive_openers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / ".market_scout.lock"
            first = ProcessLock(lock_path)
            second = ProcessLock(lock_path)
            self.assertTrue(first.acquire())
            self.assertFalse(second.acquire())
            first.release()
            self.assertTrue(second.acquire())
            second.release()


class TestSourceValidation(unittest.TestCase):
    def test_duplicate_sources_and_unmatched_excerpts(self) -> None:
        packet = (
            "Findings\n```scout-evidence\n"
            + json.dumps([
                {"url": "https://example.com/a", "excerpt": "Pro costs $20 per month for teams", "claim": "Pricing", "competitor": "Alpha", "tool": "exa"},
                {"url": "https://example.com/a", "excerpt": "Pro costs $20 per month for teams", "claim": "Dup", "competitor": "Alpha", "tool": "exa"},
                {"url": "https://example.com/b", "excerpt": "Missing quote not on page at all", "claim": "Missing", "competitor": "Beta", "tool": "tavily"},
            ])
            + "\n```"
        )
        pages = {
            "https://example.com/a": "welcome pro costs $20 per month for teams and more",
            "https://example.com/b": "completely different text on page",
        }
        with patch("market_scout.agents.validator._page_text", side_effect=lambda u: pages.get(u)):
            cleaned, evidence = validate_scout_packet(packet, "direct-exa+tavily", live_data=True)
        total, matched = evidence_counts(evidence)
        self.assertEqual((total, matched), (2, 1))
        self.assertIn("VALIDATOR:", cleaned)

    def test_live_citations_without_excerpts_are_not_counted_as_matches(self) -> None:
        packet = (
            "Findings\n```scout-evidence\n"
            + json.dumps([
                {"url": "https://example.com/no-excerpt", "excerpt": "", "claim": "Exists", "competitor": "Alpha", "tool": "exa"},
            ])
            + "\n```"
        )
        with patch("market_scout.agents.validator._page_text", return_value="page exists with text"):
            _, evidence = validate_scout_packet(packet, "direct-exa", live_data=True)
        total, matched = evidence_counts(evidence)
        self.assertEqual((total, matched), (1, 0))
        self.assertEqual(evidence[0]["status"], "no excerpt supplied")

    def test_private_dns_is_not_connected(self) -> None:
        with patch("market_scout.agents.validator.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
            self.assertIsNone(_page_text("https://internal.example.test/pricing"))


class TestDirectPipelineAndCritic(unittest.TestCase):
    def test_critic_json_extraction_and_retry(self) -> None:
        llm_client = MagicMock()
        llm_client.generate.side_effect = [
            "Here is my thought... not valid json yet",
            '```json\n{"score": 8, "approved": true, "critique": "Verified cleanly"}\n```',
        ]
        critic = CriticAgent(MarketConfig(), LLMConfig(api_key="k"), llm_client)
        res = critic.evaluate_draft("scout data", "analyst draft")
        self.assertEqual(res["score"], 8)
        self.assertTrue(res["approved"])
        self.assertFalse(res["parse_fallback"])
        self.assertEqual(llm_client.generate.call_count, 2)

    def test_pipeline_end_to_end_direct_with_validator_and_revision(self) -> None:
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                cfg = AppConfig(
                    market=MarketConfig(
                        niche="AI Agents",
                        target_audience="Engineering teams",
                        competitors=["Devin", "OpenHands"],
                        keywords=["autonomous coding agent"],
                    ),
                    llm=LLMConfig(provider="opencode-go", api_key="test-key"),
                    search=SearchConfig(
                        engine="auto",
                        exa_api_key="exa-key",
                        tavily_api_key="tvly-key",
                        direct_agentic=True,
                        min_delay_seconds=0.0,
                        max_delay_seconds=0.0,
                    ),
                    output=OutputConfig(reports_dir=str(Path(tmp) / "reports")),
                )

                pipeline = MarketScoutPipeline(cfg)
                pipeline.scout.search_tool.search = MagicMock(
                    return_value=(
                        [{
                            "title": "Devin Pricing",
                            "link": "https://cognition.ai/pricing",
                            "snippet": "Devin starts at $500 per month for teams",
                            "published": "2026-11-01",
                            "query": "Devin pricing",
                            "source_engine": "exa",
                        }],
                        "",
                        "exa",
                    )
                )

                def fake_run_with_tools(messages, tools, tool_executor, **kwargs):
                    tool_executor("web_search", {"query": "Devin pricing"})
                    return (
                        "1. Competitor Moves\nDevin starts at $500/mo.\n```scout-evidence\n"
                        '[{"url":"https://cognition.ai/pricing","excerpt":"Devin starts at $500 per month for teams","claim":"$500/mo","competitor":"Devin","published":"2026-11-01","tool":"exa"}]\n'
                        "```",
                        {"turns": 2, "tool_calls_count": 1},
                    )

                pipeline.llm_client.run_with_tools = MagicMock(side_effect=fake_run_with_tools)
                pipeline.llm_client.generate = MagicMock(
                    side_effect=[
                        "Draft 1",
                        '{"score": 5, "approved": false, "critique": "Add OpenHands numbers"}',
                        "Draft 2 revised",
                        '{"score": 9, "approved": true, "critique": "Solid matrices"}',
                        "# 📊 MARKET SCOUT EXECUTIVE INTELLIGENCE REPORT\n**Target Niche:** AI Agents\n\n## ⚡ 1. Executive Summary\nDone.",
                    ]
                )
                pipeline.llm_client.get_cumulative_tokens = MagicMock(return_value=(1500, 900))

                events = []
                with patch(
                    "market_scout.agents.validator._page_text",
                    return_value="pricing page devin starts at $500 per month for teams with unlimited seats",
                ):
                    report_path = pipeline.run(event_callback=events.append, quiet_console=True)

                self.assertTrue(report_path.is_file())
                ev_types = [e["type"] for e in events]
                self.assertIn("pipeline_start", ev_types)
                self.assertIn("tool_call", ev_types)
                self.assertIn("audit_result", ev_types)
                self.assertIn("pipeline_complete", ev_types)

                ledger = ResearchLedger(reports_dir=Path(cfg.output.reports_dir))
                runs = ledger.get_recent_runs(limit=5)
                self.assertEqual(len(runs), 1)
                self.assertEqual(runs[0]["status"], "SUCCESS")
                self.assertEqual(runs[0]["workflow_mode"], "direct")
                self.assertEqual(runs[0]["search_engine"], "direct-exa+tavily")
                self.assertEqual(runs[0]["audit_score"], 9)
                self.assertEqual(runs[0]["revisions_count"], 1)
                self.assertEqual(runs[0]["source_matched"], 1)
                self.assertEqual(runs[0]["source_total"], 1)

                saved_log = ledger.get_provider_progress(runs[0]["run_uuid"])
                self.assertIsNotNone(saved_log)
                saved_types = [row["type"] for row in saved_log]
                self.assertIn("stage_start", saved_types)
                self.assertIn("tool_call", saved_types)
                self.assertIn("audit_result", saved_types)

                stats = ledger.get_summary_stats()
                self.assertEqual(stats["total_runs"], 1)
                self.assertEqual(stats["avg_audit_score"], 9.0)

                buf_console = Console(record=True, force_terminal=False)
                dash = TerminalDashboard(buf_console, cfg, is_interactive=False)
                dash.start("run-1")
                for ev in events:
                    dash.handle_event(ev)
                dash.stop()
                render_history_view(buf_console, runs, stats)
                render_doctor_view(
                    buf_console,
                    {"llm_provider": "opencode-go", "search_engine": "exa+tavily", "all_passed": True, "checks": []},
                )
            finally:
                os.chdir(orig_cwd)


class TestWebUIServer(unittest.TestCase):
    def test_stream_cursor_continues_after_event_retention_limit(self) -> None:
        manager = RunManager()
        for idx in range(425):
            manager.on_event({"type": "log", "stage": "scout", "message": f"ev-{idx}", "timestamp": "2026-12-03T00:00:00"})
        snap = manager.snapshot()
        self.assertEqual(snap["events_count"], 425)
        batch, new_cursor, _ = manager.wait_next_events(420, timeout=0.01)
        self.assertEqual(len(batch), 5)
        self.assertEqual(new_cursor, 425)

    def test_web_ui_endpoints_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reports_dir = Path(tmp) / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            sample_md = reports_dir / "2026-12-03_ai_agents.md"
            sample_md.write_text(
                "# 📊 MARKET SCOUT EXECUTIVE INTELLIGENCE REPORT\n"
                "**Target Niche:** AI Agents  \n"
                "**Date Generated:** 2026-12-03 05:30:00  \n"
                "**Research Quality & Audit Score:** 9/10 — *Great*\n\n"
                "Hello report body.\n",
                encoding="utf-8",
            )
            secret_file = Path(tmp) / "secret.md"
            secret_file.write_text("TOP SECRET", encoding="utf-8")

            cfg = AppConfig(
                llm=LLMConfig(provider="opencode-go", api_key="sk-secret-key-should-never-leak"),
                search=SearchConfig(exa_api_key="exa-secret-leak", tavily_api_key="tvly-secret-should-never-leak"),
                output=OutputConfig(reports_dir=str(reports_dir)),
            )

            server = MarketScoutWebServer(("127.0.0.1", 0), base_config=cfg)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                base = f"http://127.0.0.1:{port}"

                with urllib.request.urlopen(f"{base}/") as r:
                    self.assertEqual(r.status, 200)
                    html = r.read().decode("utf-8")
                    self.assertIn("Market Scout", html)
                    self.assertIn('id="launch-form"', html)
                    self.assertIn('id="f-engine"', html)

                with urllib.request.urlopen(f"{base}/api/config") as r:
                    self.assertEqual(r.status, 200)
                    raw_cfg = r.read().decode("utf-8")
                    self.assertNotIn("sk-secret-key-should-never-leak", raw_cfg)
                    self.assertNotIn("exa-secret-leak", raw_cfg)
                    self.assertNotIn("tvly-secret-should-never-leak", raw_cfg)
                    parsed_cfg = json.loads(raw_cfg)
                    self.assertNotIn("acp", parsed_cfg)
                    self.assertTrue(parsed_cfg["llm"]["has_api_key"])
                    self.assertTrue(parsed_cfg["search"]["has_exa_key"])
                    self.assertTrue(parsed_cfg["search"]["has_tavily_key"])

                with urllib.request.urlopen(f"{base}/api/history") as r:
                    self.assertEqual(r.status, 200)
                    hist = json.loads(r.read().decode("utf-8"))
                    self.assertIn("stats", hist)
                    self.assertIn("runs", hist)

                with urllib.request.urlopen(f"{base}/api/reports") as r:
                    self.assertEqual(r.status, 200)
                    reps = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(len(reps["reports"]), 1)
                    self.assertEqual(reps["reports"][0]["filename"], "2026-12-03_ai_agents.md")

                with urllib.request.urlopen(f"{base}/api/reports/2026-12-03_ai_agents.md") as r:
                    self.assertEqual(r.status, 200)
                    rep_detail = json.loads(r.read().decode("utf-8"))
                    self.assertIn("Hello report body.", rep_detail["content"])

                with urllib.request.urlopen(f"{base}/api/run/status") as r:
                    self.assertEqual(r.status, 200)
                    st = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(st["status"], "idle")

                for bad_path in ["/api/reports/..%2Fsecret.md", "/api/reports/nonexistent.md"]:
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"{base}{bad_path}")
                    self.assertIn(ctx.exception.code, (400, 404))
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
