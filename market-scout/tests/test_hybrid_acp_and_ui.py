"""Comprehensive tests for Hybrid OpenCode ACP workflow, contracts, pipeline, and UI."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from market_scout.acp.client import ACPError, ACPResult, ACPToolCall, OpenCodeACPClient
from market_scout.agents.critic import CriticAgent
from market_scout.agents.scout import ScoutAgent
from market_scout.agents.validator import _page_text, evidence_counts, validate_scout_packet
from market_scout.config import ACPConfig, AppConfig, LLMConfig, MarketConfig, OutputConfig, SearchConfig, load_config
from market_scout.db.ledger import ResearchLedger
from market_scout.pipeline import MarketScoutPipeline
from market_scout.schemas.contracts import CriticEvaluationSchema, ICEActionItem, PainPointOpportunityItem
from market_scout.ui.terminal import TerminalDashboard, render_doctor_view, render_history_view
from market_scout.ui.web import MarketScoutWebServer, RunManager
from rich.console import Console


FAKE_ACP_SERVER_CODE = r'''
import json
import sys

mode_arg = sys.argv[1] if len(sys.argv) > 1 else "normal"

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "FakeOpenCode", "version": "0.0.1"},
                "agentCapabilities": {"loadSession": True},
            },
        })
    elif method == "session/new":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": "ses_fake_123",
                "configOptions": [
                    {
                        "id": "model",
                        "currentValue": "opencode/fake-default",
                        "options": [
                            {"value": "opencode/fake-default", "name": "Fake Default"},
                            {"value": "opencode/fake-pro", "name": "Fake Pro"},
                        ],
                    },
                    {"id": "mode", "currentValue": "build", "options": [{"value": "build"}, {"value": "plan"}]},
                ],
            },
        })
    elif method == "session/set_config_option":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": []}})
    elif method == "session/prompt":
        if mode_arg == "timeout":
            continue
        if mode_arg == "error":
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "Simulated credential error"}})
            continue

        # Ask permission for websearch (should be allowed when allow_web_tools=True)
        send({
            "jsonrpc": "2.0",
            "id": 9001,
            "method": "session/request_permission",
            "params": {
                "sessionId": "ses_fake_123",
                "toolCall": {"toolCallId": "tc1", "kind": "search", "title": "websearch 'cursor complaints'"},
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once"},
                    {"optionId": "reject_once", "kind": "reject_once"},
                ],
            },
        })
        p1 = json.loads(sys.stdin.readline())
        p1_allowed = p1["result"]["outcome"].get("optionId") == "allow_once"

        # Ask permission for bash (must ALWAYS be rejected!)
        send({
            "jsonrpc": "2.0",
            "id": 9002,
            "method": "session/request_permission",
            "params": {
                "sessionId": "ses_fake_123",
                "toolCall": {"toolCallId": "tc2", "kind": "execute", "name": "bash", "title": "bash ls"},
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once"},
                    {"optionId": "reject_once", "kind": "reject_once"},
                ],
            },
        })
        p2 = json.loads(sys.stdin.readline())
        p2_rejected = p2["result"]["outcome"].get("optionId") == "reject_once"

        # Ask permission for webfetch (should be allowed, unless max_tool_calls=1)
        send({
            "jsonrpc": "2.0",
            "id": 9003,
            "method": "session/request_permission",
            "params": {
                "sessionId": "ses_fake_123",
                "toolCall": {"toolCallId": "tc3", "kind": "fetch", "title": "webfetch https://example.com/pricing"},
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once"},
                    {"optionId": "reject_once", "kind": "reject_once"},
                ],
            },
        })
        p3 = json.loads(sys.stdin.readline())
        p3_allowed = p3["result"]["outcome"].get("optionId") == "allow_once"

        if p1_allowed:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "ses_fake_123",
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc1",
                        "kind": "search",
                        "title": "websearch 'cursor complaints'",
                        "status": "in_progress",
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "ses_fake_123",
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc1",
                        "status": "completed",
                        "rawOutput": "Found 6 complaints on Reddit",
                    },
                },
            })
        if p3_allowed:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "ses_fake_123",
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc3",
                        "kind": "fetch",
                        "title": "webfetch https://example.com/pricing",
                        "status": "completed",
                    },
                },
            })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "ses_fake_123",
                "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking..."}},
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "ses_fake_123",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {
                        "type": "text",
                        "text": f"p1={p1_allowed};p2_rejected={p2_rejected};p3={p3_allowed}\n1. Competitor Moves\nVerified findings.",
                    },
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "ses_fake_123",
                "update": {"sessionUpdate": "usage_update", "used": 1200, "size": 200000, "cost": {"amount": 0.0, "currency": "USD"}},
            },
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
'''


class TestConfigAndContracts(unittest.TestCase):
    def test_provider_override_is_local_to_run(self) -> None:
        with patch.dict(os.environ, {"ACP_PROVIDER": "opencode", "ACP_COMMAND": "/custom/opencode", "ACP_SCOUT_MODEL": "opencode/test", "WORKFLOW_MODE": "direct"}):
            cfg = ACPConfig(args=["acp", "--custom"])
            run_cfg = cfg.model_copy(deep=True)
            run_cfg.select_for_run(provider="agy", mode="hybrid", model="gemini-test")
            self.assertEqual(run_cfg.get_effective_command(), "agy")
            self.assertIn("--sandbox", run_cfg.get_effective_args())
            self.assertEqual(run_cfg.get_model_for_role("scout"), "gemini-test")
            self.assertTrue(run_cfg.uses_acp_for("scout"))
            self.assertFalse(run_cfg.uses_acp_for("critic"))
            self.assertEqual(cfg.get_effective_command(), "/custom/opencode")
            self.assertEqual(cfg.get_effective_args(), ["acp", "--custom"])
            self.assertEqual(cfg.get_model_for_role("scout"), "opencode/test")
            self.assertFalse(cfg.uses_acp_for("scout"))

    def test_acp_config_modes_and_env_overrides(self) -> None:
        cfg = ACPConfig()
        self.assertEqual(cfg.get_effective_workflow_mode(), "hybrid")
        self.assertTrue(cfg.uses_acp_for("scout"))
        self.assertFalse(cfg.uses_acp_for("analyst"))
        self.assertFalse(cfg.uses_acp_for("critic"))

        all_acp_cfg = ACPConfig(workflow_mode="all_acp")
        self.assertTrue(all_acp_cfg.uses_acp_for("scout"))
        self.assertTrue(all_acp_cfg.uses_acp_for("analyst"))
        self.assertTrue(all_acp_cfg.uses_acp_for("critic"))

        direct_cfg = ACPConfig(workflow_mode="direct")
        self.assertFalse(direct_cfg.uses_acp_for("scout"))

        old_env = os.environ.copy()
        try:
            os.environ["WORKFLOW_MODE"] = "all_acp"
            os.environ["ACP_SCOUT_MODEL"] = "opencode/test-scout"
            self.assertEqual(cfg.get_effective_workflow_mode(), "all_acp")
            self.assertEqual(cfg.get_model_for_role("scout"), "opencode/test-scout")

            os.environ["ACP_ENABLED"] = "false"
            self.assertEqual(cfg.get_effective_workflow_mode(), "direct")
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_legacy_yaml_loads_without_acp_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yml = Path(tmp) / "legacy.yaml"
            yml.write_text("market:\n  niche: 'Test Niche'\n", encoding="utf-8")
            cfg = load_config(str(yml))
            self.assertEqual(cfg.market.niche, "Test Niche")
            self.assertEqual(cfg.acp.workflow_mode, "hybrid")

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


class TestOpenCodeACPClient(unittest.TestCase):
    def test_mock_acp_streaming_permissions_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_acp.py"
            script.write_text(FAKE_ACP_SERVER_CODE, encoding="utf-8")

            # Normal run with max_tool_calls=2 (allows tc1 websearch + tc3 webfetch, rejects tc2 bash)
            cfg = ACPConfig(command=sys.executable, args=[str(script), "normal"], max_tool_calls=2, timeout_seconds=15)
            client = OpenCodeACPClient(cfg)
            events = []
            progress = []
            client.progress_callback = progress.append
            res = client.run_prompt("Research competitors", allow_web_tools=True, model="opencode/fake-pro", event_callback=events.append)

            self.assertIn("p1=True;p2_rejected=True;p3=True", res.text)
            self.assertEqual(res.thoughts, "thinking...")
            self.assertEqual(len(res.tool_calls), 2)
            self.assertEqual(res.usage.get("used"), 1200)
            self.assertTrue(any(ev["type"] == "tool_call" for ev in events))
            self.assertTrue(any(ev["type"] == "warning" and "bash" in ev["message"].lower() for ev in events))
            phases = [event["data"]["phase"] for event in progress]
            self.assertEqual(phases.count("response_started"), 1)
            self.assertEqual(phases[-1], "response_completed")
            self.assertIn("opencode/fake-pro", json.dumps(progress))
            for private in ("Research competitors", "cursor complaints", "Verified findings", "thinking..."):
                self.assertNotIn(private, json.dumps(progress))

            # Capped run with max_tool_calls=1 (tc1 allowed, tc3 capped)
            cfg_cap = ACPConfig(command=sys.executable, args=[str(script), "normal"], max_tool_calls=1, timeout_seconds=15)
            res_cap = OpenCodeACPClient(cfg_cap).run_prompt("Research", allow_web_tools=True)
            self.assertIn("p1=True;p2_rejected=True;p3=False", res_cap.text)

            # Tool-less run (allow_web_tools=False -> p1 also rejected)
            res_no_tools = OpenCodeACPClient(cfg).run_prompt("Synthesize", allow_web_tools=False)
            self.assertIn("p1=False;p2_rejected=True;p3=False", res_no_tools.text)

            # Probe test
            probe = client.probe(timeout_seconds=10)
            self.assertTrue(probe["available"])
            self.assertEqual(probe["agent_name"], "FakeOpenCode")
            self.assertEqual(len(probe["available_models"]), 2)

            # Error handling
            err_cfg = ACPConfig(command=sys.executable, args=[str(script), "error"], timeout_seconds=10)
            with self.assertRaises(ACPError):
                OpenCodeACPClient(err_cfg).run_prompt("Fail please")

            timed_out = OpenCodeACPClient(ACPConfig(command=sys.executable, args=[str(script), "timeout"]))
            timeout_progress = []
            timed_out.progress_callback = timeout_progress.append
            with self.assertRaisesRegex(ACPError, "timed out"):
                timed_out.run_prompt("Private prompt", timeout_seconds=1)
            timeout = next(ev["data"] for ev in timeout_progress if ev["data"]["phase"] == "timeout")
            self.assertEqual(timeout["operation"], "session/prompt")
            self.assertEqual(timeout["request_id"], 3)
            self.assertEqual(timeout["timeout_seconds"], 1)
            self.assertGreater(timeout["idle_seconds"], 0)
            self.assertNotIn("Private prompt", json.dumps(timeout_progress))

    def test_real_opencode_acp_probe(self) -> None:
        if not shutil.which("opencode"):
            self.skipTest("opencode binary not installed")
        probe = OpenCodeACPClient(ACPConfig()).probe(timeout_seconds=15.0)
        self.assertTrue(probe["available"], f"Probe failed: {probe}")
        self.assertEqual(probe["agent_name"], "OpenCode")
        self.assertGreater(len(probe["available_models"]), 0)


class TestHybridAgentsAndPipeline(unittest.TestCase):
    def test_scout_acp_and_fallback(self) -> None:
        market_cfg = MarketConfig(niche="AI Coding", target_audience="Devs", competitors=["Cursor", "Aider"], keywords=["ai ide"])
        llm_cfg = LLMConfig(api_key="test-key")
        search_cfg = SearchConfig(engine="mock", max_queries=2, min_delay_seconds=0.0, max_delay_seconds=0.0)
        llm_client = MagicMock()
        llm_client.generate.return_value = "Legacy summary packet"

        acp_cfg = ACPConfig(workflow_mode="hybrid", fallback_to_search_tool=True)
        acp_client = MagicMock()
        acp_client.run_prompt.return_value = ACPResult(
            text="1. Competitor Moves\nCursor pricing complaints.",
            tool_calls=[
                ACPToolCall(tool_call_id="1", title="websearch Cursor", kind="search", status="completed"),
                ACPToolCall(tool_call_id="2", title="webfetch pricing", kind="fetch", status="completed"),
            ],
            duration_seconds=1.5,
            session_id="ses_1",
            model="opencode/test",
        )

        scout = ScoutAgent(market_cfg, llm_cfg, search_cfg, llm_client, acp_cfg=acp_cfg, acp_client=acp_client)
        packet, meta = scout.run()
        self.assertEqual(meta["engine_used"], "opencode-acp")
        self.assertEqual(meta["websearch_calls"], 1)
        self.assertEqual(meta["webfetch_calls"], 1)
        self.assertEqual(acp_client.run_prompt.call_args.kwargs["timeout_seconds"], 480.0)
        self.assertTrue(meta["is_live_data"])
        self.assertIn("DATA INTEGRITY STATUS (OpenCode ACP Live Web Research)", packet)

        # Fallback test when ACP raises ACPError
        acp_client.run_prompt.side_effect = ACPError("Invalid credential")
        events = []
        fb_packet, fb_meta = scout.run(event_callback=events.append)
        self.assertEqual(fb_meta["engine_used"], "mock")
        self.assertEqual(fb_meta["fallback_from"], "opencode-acp")
        self.assertTrue(any(e["type"] == "warning" for e in events))
        self.assertIn("Legacy summary packet", fb_packet)

    def test_all_acp_scout_fallback_keeps_synthesis_on_acp(self) -> None:
        market = MarketConfig(niche="Company websites", target_audience="Small businesses", competitors=["Example"], keywords=["Web design"])
        llm = LLMConfig(api_key="")
        search = SearchConfig(engine="mock", max_queries=1, min_delay_seconds=0.0, max_delay_seconds=0.0)
        llm_client, acp_client = MagicMock(), MagicMock()
        acp_client.run_prompt.side_effect = [ACPError("Scout timed out."), ACPResult(text="ACP fallback summary")]
        scout = ScoutAgent(market, llm, search, llm_client, ACPConfig(provider="agy", workflow_mode="all_acp"), acp_client)

        packet, meta = scout.run()

        self.assertIn("ACP fallback summary", packet)
        self.assertEqual(meta["fallback_from"], "agy-acp")
        calls = acp_client.run_prompt.call_args_list
        self.assertEqual([call.kwargs["allow_web_tools"] for call in calls], [True, False])
        self.assertIn("RAW EVIDENCE EXCERPTS", calls[-1].kwargs["prompt"])
        llm_client.generate.assert_not_called()

    def test_scout_failure_is_attributed_to_scout_in_dashboard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = AppConfig(output=OutputConfig(reports_dir=directory))
            pipeline = MarketScoutPipeline(config)
            manager = RunManager()
            def fail_scout(**kwargs):
                pipeline.acp_client.progress_callback({
                    "type": "provider_progress",
                    "message": "Provider timed out",
                    "data": {"phase": "timeout", "operation": "session/prompt"},
                })
                raise ACPError("Scout timed out.")

            with patch.object(pipeline.scout, "run", side_effect=fail_scout):
                with self.assertRaisesRegex(ACPError, "Scout timed out"):
                    pipeline.run(event_callback=manager.on_event, quiet_console=True)

            snapshot = manager.snapshot()
            self.assertEqual(snapshot["status"], "failed")
            self.assertEqual(snapshot["stages"]["scout"]["status"], "FAILED")
            self.assertEqual(snapshot["stages"]["scout"]["detail"], "Scout timed out.")
            self.assertIsNotNone(snapshot["stages"]["scout"]["elapsed"])
            self.assertEqual(snapshot["events"][-1]["stage"], "scout")
            ledger = ResearchLedger(reports_dir=Path(directory))
            run_uuid = ledger.get_recent_runs()[0]["run_uuid"]
            saved = ledger.get_provider_progress(run_uuid)
            self.assertEqual(saved[0]["stage"], "scout")
            self.assertEqual(saved[0]["data"]["phase"], "timeout")
            self.assertIsNone(pipeline.acp_client.progress_callback)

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

    def test_pipeline_end_to_end_hybrid_with_revision(self) -> None:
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
                    llm=LLMConfig(api_key="test-key"),
                    search=SearchConfig(engine="mock", max_queries=2, min_delay_seconds=0.0, max_delay_seconds=0.0),
                    acp=ACPConfig(workflow_mode="hybrid"),
                    output=OutputConfig(reports_dir=str(Path(tmp) / "reports")),
                )

                pipeline = MarketScoutPipeline(cfg)

                def fake_acp_run_prompt(*args, **kwargs):
                    cb = kwargs.get("event_callback")
                    tc = ACPToolCall("1", "websearch Devin", "search", "completed")
                    if cb:
                        cb({
                            "type": "tool_call",
                            "message": "[search] websearch Devin (completed)",
                            "data": tc.to_dict(),
                        })
                    return ACPResult(
                        text="1. Competitor Moves\nDevin & OpenHands details.\n```scout-evidence\n"
                        + json.dumps([{
                            "url": "https://example.com/pricing",
                            "excerpt": "The published starting price is 10 dollars.",
                            "claim": "Starting price",
                            "competitor": "OpenHands",
                            "tool": "websearch",
                        }]) + "\n```",
                        tool_calls=[tc],
                        duration_seconds=0.8,
                        session_id="ses_e2e",
                        model="opencode/test",
                    )

                pipeline.acp_client = MagicMock()
                pipeline.acp_client.run_prompt.side_effect = fake_acp_run_prompt
                pipeline.scout.acp_client = pipeline.acp_client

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
                with patch("market_scout.agents.validator._page_text", return_value="the published starting price is 10 dollars."):
                    report_path = pipeline.run(event_callback=events.append, quiet_console=True)
                self.assertTrue(report_path.is_file())
                self.assertIn("1 of 1 unique sources had a matching excerpt", report_path.read_text())
                validation = next(e["data"] for e in events if e["type"] == "stage_complete" and e["stage"] == "validator")
                self.assertEqual(validation["source_matched"], 1)
                self.assertIn({"competitor": "OpenHands", "matched": True}, validation["coverage"])

                ev_types = [e["type"] for e in events]
                self.assertIn("pipeline_start", ev_types)
                self.assertIn("stage_start", ev_types)
                self.assertIn("tool_call", ev_types)
                self.assertIn("audit_result", ev_types)
                self.assertIn("pipeline_complete", ev_types)

                ledger = ResearchLedger(reports_dir=Path(cfg.output.reports_dir))
                runs = ledger.get_recent_runs(limit=5)
                self.assertEqual(len(runs), 1)
                self.assertEqual(runs[0]["status"], "SUCCESS")
                self.assertEqual(runs[0]["workflow_mode"], "hybrid")
                self.assertEqual(runs[0]["search_engine"], "opencode-acp")
                self.assertEqual(runs[0]["audit_score"], 9)
                self.assertEqual(runs[0]["revisions_count"], 1)
                self.assertEqual((runs[0]["source_matched"], runs[0]["source_total"]), (1, 1))

                stats = ledger.get_summary_stats()
                self.assertEqual(stats["total_runs"], 1)
                self.assertEqual(stats["avg_audit_score"], 9.0)

                # Smoke test Rich terminal UI rendering (non-TTY)
                buf_console = Console(record=True, force_terminal=False)
                dash = TerminalDashboard(buf_console, cfg, is_interactive=False)
                dash.start("run-1")
                for ev in events:
                    dash.handle_event(ev)
                dash.stop()
                render_history_view(buf_console, runs, stats)
                render_doctor_view(buf_console, {"workflow_mode": "hybrid", "all_passed": True, "checks": [], "acp_probe": {"available": True, "available_models": []}})
            finally:
                os.chdir(orig_cwd)


class TestSourceValidation(unittest.TestCase):
    def test_live_citations_without_excerpts_are_not_counted_as_matches(self) -> None:
        packet = 'See [original source](https://example.com/pricing#section).\n```json\n[{"url":"https://example.com/overview"}]\n```'
        with patch("market_scout.agents.validator._page_text", return_value="available public page"):
            _, evidence = validate_scout_packet(packet, "agy-acp")
        self.assertEqual(evidence_counts(evidence), (2, 0))
        self.assertEqual([item["status"] for item in evidence], ["no excerpt supplied", "no excerpt supplied"])
        self.assertEqual(evidence[1]["url"], "https://example.com/pricing")

    def test_duplicate_sources_and_unmatched_excerpts(self) -> None:
        row = {"url": "https://Example.com/pricing#extra", "excerpt": "The listed cost is ten dollars per seat.", "claim": "Seat pricing"}
        packet = "Unverified Scout text\n```scout-evidence\n" + json.dumps([
            row, {**row, "url": "https://example.com/pricing"},
            {**row, "url": "https://example.com/other"},
            {**row, "excerpt": " " * 30},
        ]) + "\n```"
        with patch("market_scout.agents.validator._page_text", side_effect=lambda url: row["excerpt"].lower() if url.endswith("/pricing") else "different page") as fetch:
            packet, evidence = validate_scout_packet(packet, "agy-acp")
        self.assertEqual(fetch.call_count, 2)
        self.assertNotIn("```scout-evidence", packet)
        self.assertEqual(evidence_counts(evidence), (2, 1))
        self.assertEqual([item["status"] for item in evidence], ["excerpt matched", "excerpt not found"])

    def test_private_dns_is_not_connected(self) -> None:
        with patch("market_scout.agents.validator.socket.create_connection") as connect:
            self.assertIsNone(_page_text("http://127.0.0.1/"))
            connect.assert_not_called()


class TestWebUIServer(unittest.TestCase):
    def test_stream_cursor_continues_after_event_retention_limit(self) -> None:
        manager = RunManager()
        for number in range(400):
            manager.on_event({"type": "log", "message": str(number)})
        cursor = manager.snapshot()["events_count"]
        manager.on_event({"type": "stream_chunk", "message": "Private answer body"})
        manager.on_event({"type": "provider_progress", "message": "New provider event"})
        events, new_cursor, _ = manager.wait_next_events(cursor, timeout=0)
        self.assertEqual(new_cursor, cursor + 1)
        self.assertEqual([event["message"] for event in events], ["New provider event"])

    def test_web_ui_endpoints_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reports_dir = Path(tmp) / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            sample_md = reports_dir / "2026-11-27_ai_agents.md"
            sample_md.write_text(
                "# 📊 MARKET SCOUT EXECUTIVE INTELLIGENCE REPORT\n"
                "**Target Niche:** AI Agents  \n"
                "**Date Generated:** 2026-11-27 12:00:00  \n"
                "**Research Quality & Audit Score:** 9/10 — *Great*\n\n"
                "Hello report body.\n",
                encoding="utf-8",
            )
            secret_file = Path(tmp) / "secret.md"
            secret_file.write_text("TOP SECRET", encoding="utf-8")

            cfg = AppConfig(
                llm=LLMConfig(api_key="sk-secret-key-should-never-leak"),
                search=SearchConfig(tavily_api_key="tvly-secret-should-never-leak"),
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

                with urllib.request.urlopen(f"{base}/api/config") as r:
                    self.assertEqual(r.status, 200)
                    raw_cfg = r.read().decode("utf-8")
                    self.assertNotIn("sk-secret-key-should-never-leak", raw_cfg)
                    self.assertNotIn("tvly-secret-should-never-leak", raw_cfg)
                    parsed_cfg = json.loads(raw_cfg)
                    self.assertTrue(parsed_cfg["llm"]["has_api_key"])
                    self.assertEqual({provider["id"] for provider in parsed_cfg["acp"]["providers"]}, {"opencode", "agy", "codex"})

                request = urllib.request.Request(
                    f"{base}/api/run",
                    data=json.dumps({"workflow_mode": "hybrid", "scout_provider": "agy"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with patch.object(server.run_manager, "start_run", return_value="test-run") as start_run:
                    with urllib.request.urlopen(request) as r:
                        self.assertEqual(r.status, 202)
                        self.assertEqual(json.load(r)["scout_provider"], "agy")
                    run_config = start_run.call_args.args[0]
                    self.assertEqual(run_config.acp.get_effective_command(), "agy")
                    self.assertEqual(run_config.acp.get_effective_workflow_mode(), "hybrid")

                with patch.object(server.run_manager, "start_run") as start_run:
                    with patch.object(server, "server_address", ("0.0.0.0", port)):
                        with self.assertRaises(urllib.error.HTTPError) as shared:
                            urllib.request.urlopen(request)
                        self.assertEqual(shared.exception.code, 403)
                    request.add_header("Origin", "https://example.com")
                    with self.assertRaises(urllib.error.HTTPError) as foreign:
                        urllib.request.urlopen(request)
                    self.assertEqual(foreign.exception.code, 403)
                    start_run.assert_not_called()

                with urllib.request.urlopen(f"{base}/api/history") as r:
                    self.assertEqual(r.status, 200)
                    hist = json.loads(r.read().decode("utf-8"))
                    self.assertIn("stats", hist)
                    self.assertIn("runs", hist)
                ledger = ResearchLedger(reports_dir=reports_dir)
                run_uuid = str(uuid.uuid4())
                ledger.log_start(run_uuid, "Old run")
                with urllib.request.urlopen(f"{base}/api/run/progress?run_uuid={run_uuid}") as r:
                    self.assertEqual(json.load(r), {"events": []})
                ledger.log_provider_progress(run_uuid, {
                    "timestamp": "2026-12-02T12:00:00", "stage": "scout",
                    "message": "Provider session ready", "data": {"phase": "session_ready"},
                })
                with urllib.request.urlopen(f"{base}/api/run/progress?run_uuid={run_uuid}") as r:
                    self.assertEqual(json.load(r)["events"][0]["data"]["phase"], "session_ready")

                with urllib.request.urlopen(f"{base}/api/reports") as r:
                    self.assertEqual(r.status, 200)
                    reps = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(len(reps["reports"]), 1)
                    self.assertEqual(reps["reports"][0]["filename"], "2026-11-27_ai_agents.md")

                with urllib.request.urlopen(f"{base}/api/reports/2026-11-27_ai_agents.md") as r:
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
