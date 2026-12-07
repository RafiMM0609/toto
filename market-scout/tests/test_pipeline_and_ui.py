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
from market_scout.agents.lead_scout import extract_contacts_from_text, extract_lead_payload, leads_to_csv
from market_scout.agents.validator import _page_text, evidence_counts, validate_scout_packet
from market_scout.config import AppConfig, LLMConfig, MarketConfig, OutputConfig, SearchConfig, load_config
from market_scout.db.ledger import ResearchLedger
from market_scout.pipeline import MarketScoutPipeline
from market_scout.schemas.contracts import CriticEvaluationSchema, ICEActionItem, PainPointOpportunityItem
from market_scout.tools.search import SearchTool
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
                    self.assertIn('id="readiness-card"', html)
                    self.assertIn('id="report-jump-bar"', html)
                    self.assertIn('id="ledger-filter"', html)
                    self.assertIn('id="settings-form"', html)
                    self.assertIn('id="mode-switch"', html)
                    self.assertIn('id="s-serper-key"', html)
                    self.assertIn('id="export-csv-btn"', html)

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

    def test_settings_api_persists_without_leaking_secrets_and_enforces_guards(self) -> None:
        env_keys = ("OPENCODE_API_KEY", "OPENROUTER_API_KEY", "EXA_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY")
        prev_env = {k: os.environ.get(k) for k in env_keys}
        with tempfile.TemporaryDirectory() as tmp:
            reports_dir = Path(tmp) / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            cfg_file = Path(tmp) / "config.yaml"
            env_file = Path(tmp) / ".env"
            cfg_file.write_text(
                f"llm:\n  provider: opencode-go\n  api_key_env: OPENCODE_API_KEY\n"
                f"search:\n  engine: auto\n"
                f"output:\n  reports_dir: '{reports_dir}'\n",
                encoding="utf-8",
            )
            server = MarketScoutWebServer(
                ("127.0.0.1", 0),
                config_path=str(cfg_file),
                env_path=env_file,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                base = f"http://127.0.0.1:{port}"
                payload = json.dumps({
                    "llm_provider": "openrouter",
                    "scout_model": "deepseek/deepseek-chat",
                    "analyst_model": "anthropic/claude-3.5-sonnet",
                    "critic_model": "openai/gpt-4o-mini",
                    "search_engine": "exa+tavily",
                    "llm_api_key": "sk-or-test-secret-value-123",
                    "exa_api_key": "exa-test-secret-value-456",
                    "tavily_api_key": "tvly-test-secret-value-789",
                    "serper_api_key": "serper-test-secret-value-000",
                }).encode("utf-8")

                req = urllib.request.Request(
                    f"{base}/api/settings",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 200)
                    raw = r.read().decode("utf-8")

                for secret in (
                    "sk-or-test-secret-value-123",
                    "exa-test-secret-value-456",
                    "tvly-test-secret-value-789",
                    "serper-test-secret-value-000",
                ):
                    self.assertNotIn(secret, raw)

                body = json.loads(raw)
                self.assertEqual(
                    body["saved_keys"],
                    ["EXA_API_KEY", "OPENROUTER_API_KEY", "SERPER_API_KEY", "TAVILY_API_KEY"],
                )
                self.assertEqual(body["config"]["llm"]["provider"], "openrouter")
                self.assertEqual(body["config"]["llm"]["scout_model"], "deepseek/deepseek-chat")
                self.assertEqual(body["config"]["llm"]["analyst_model"], "anthropic/claude-3.5-sonnet")
                self.assertEqual(body["config"]["llm"]["critic_model"], "openai/gpt-4o-mini")
                self.assertTrue(body["config"]["llm"]["has_api_key"])
                self.assertTrue(body["config"]["search"]["has_exa_key"])
                self.assertTrue(body["config"]["search"]["has_tavily_key"])
                self.assertTrue(body["config"]["search"]["has_serper_key"])
                self.assertEqual(body["config"]["search"]["configured_engine"], "exa+tavily")
                self.assertIn("checks", body["diagnostics"])

                self.assertTrue(env_file.is_file())
                if os.name == "posix":
                    self.assertEqual(env_file.stat().st_mode & 0o777, 0o600)
                env_text = env_file.read_text(encoding="utf-8")
                self.assertIn("OPENROUTER_API_KEY=sk-or-test-secret-value-123", env_text)
                self.assertIn("EXA_API_KEY=exa-test-secret-value-456", env_text)
                self.assertIn("TAVILY_API_KEY=tvly-test-secret-value-789", env_text)

                reloaded = load_config(str(cfg_file))
                self.assertEqual(reloaded.llm.provider, "openrouter")
                self.assertEqual(reloaded.llm.get_model_for_agent("analyst"), "anthropic/claude-3.5-sonnet")
                self.assertEqual(reloaded.search.engine, "exa+tavily")

                # Reject non-JSON content type
                bad_ct = urllib.request.Request(
                    f"{base}/api/settings",
                    data=b"{}",
                    headers={"Content-Type": "text/plain"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_ct)
                self.assertEqual(ctx.exception.code, 415)

                # Reject cross-origin requests
                bad_origin = urllib.request.Request(
                    f"{base}/api/settings",
                    data=b'{"search_engine":"auto"}',
                    headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_origin)
                self.assertEqual(ctx.exception.code, 403)

                # Reject invalid provider / engine
                for bad_payload in (
                    {"llm_provider": "unknown-provider"},
                    {"search_engine": "bing"},
                    {"hoster_base_url": "ftp://invalid.example"},
                ):
                    bad_req = urllib.request.Request(
                        f"{base}/api/settings",
                        data=json.dumps(bad_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req)
                    self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                for k, v in prev_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


class TestClientLeadScoutAndSerper(unittest.TestCase):
    def test_contact_extraction_and_csv_formula_safety(self) -> None:
        contacts = extract_contacts_from_text(
            "Hubungi kami di +62 812-9988-7766 atau cs@glowclinic.id dan https://instagram.com/glowclinic.id"
        )
        self.assertEqual(contacts["email"], "cs@glowclinic.id")
        self.assertEqual(contacts["whatsapp"], "https://wa.me/6281299887766")
        self.assertIn("instagram.com/glowclinic.id", contacts["social"])

        csv_text = leads_to_csv([{"company": "=HYPERLINK(\"http://evil\")", "fit_score": 9, "phone": "+628123"}])
        self.assertIn("'=HYPERLINK", csv_text)
        self.assertIn("'+628123", csv_text)

    def test_serper_maps_search_places(self) -> None:
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "places": [
                {
                    "title": "Glow Dental Jakarta",
                    "website": "https://glowdental.id",
                    "phoneNumber": "+62 811-2233-4455",
                    "address": "Jl. Kemang Raya No. 8, Jakarta",
                    "rating": 4.8,
                    "ratingCount": 210,
                    "category": "Dental Clinic",
                    "cid": "123456",
                }
            ]
        }
        fake_client = MagicMock()
        fake_client.__enter__.return_value.post.return_value = fake_resp

        tool = SearchTool(engine="auto", serper_api_key="serper-key-123")
        with patch("market_scout.tools.search.httpx.Client", return_value=fake_client):
            places, err, eng = tool.search_places("dental clinic", location="Jakarta", max_results=5)

        self.assertEqual(err, "")
        self.assertEqual(eng, "serper-maps")
        self.assertEqual(len(places), 1)
        self.assertEqual(places[0]["name"], "Glow Dental Jakarta")
        self.assertEqual(places[0]["phone"], "+62 811-2233-4455")
        self.assertIn("cid=123456", places[0]["maps_url"])

    def test_client_lead_scout_pipeline_and_csv_endpoint(self) -> None:
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                reports_dir = Path(tmp) / "reports"
                cfg = AppConfig(
                    market=MarketConfig(
                        mode="clients",
                        niche="Klinik Kecantikan",
                        offer="Jasa Automasi CS WhatsApp AI",
                        geography="Jakarta",
                        target_count=5,
                    ),
                    llm=LLMConfig(provider="opencode-go", api_key="test-key"),
                    search=SearchConfig(
                        engine="auto",
                        exa_api_key="exa-key",
                        serper_api_key="serper-key",
                        min_delay_seconds=0.0,
                        max_delay_seconds=0.0,
                    ),
                    output=OutputConfig(reports_dir=str(reports_dir)),
                )

                pipeline = MarketScoutPipeline(cfg)
                pipeline.lead_scout.search_tool.search_places = MagicMock(
                    return_value=(
                        [
                            {
                                "name": "Aura Skin Clinic",
                                "website": "https://auraskin.id",
                                "phone": "+62 812-3344-5566",
                                "address": "Jakarta Selatan",
                                "rating": 4.9,
                                "rating_count": 320,
                                "category": "Beauty Clinic",
                                "maps_url": "https://www.google.com/maps?cid=999",
                                "source_engine": "serper-maps",
                            }
                        ],
                        "",
                        "serper-maps",
                    )
                )
                pipeline.lead_scout.search_tool.search = MagicMock(return_value=([], "no extra", "exa"))
                pipeline.lead_scout.search_tool.extract_page = MagicMock(
                    return_value=(
                        {
                            "url": "https://auraskin.id",
                            "title": "Aura Skin Clinic",
                            "content": "Booking perawatan via WhatsApp +62 812-3344-5566 atau hello@auraskin.id",
                        },
                        "",
                        "exa",
                    )
                )
                pipeline.llm_client.generate = MagicMock(
                    return_value=json.dumps([
                        {
                            "idx": 0,
                            "fit_score": 9,
                            "buying_signal": "High booking volume via manual WhatsApp (320 reviews)",
                            "fit_reason": "Active Jakarta clinic using WhatsApp for patient booking",
                            "outreach_whatsapp": "Halo tim Aura Skin Clinic, boleh kirim demo singkat automasi booking WA?",
                            "outreach_email": "Subject: Automasi Booking WA untuk Aura Skin Clinic\n\nHalo tim Aura Skin...",
                        }
                    ])
                )
                pipeline.llm_client.get_cumulative_tokens = MagicMock(return_value=(800, 400))

                report_path = pipeline.run(quiet_console=True)
                self.assertTrue(report_path.is_file())
                raw_md = report_path.read_text(encoding="utf-8")
                payload, clean_md = extract_lead_payload(raw_md)
                self.assertIsNotNone(payload)
                self.assertEqual(len(payload["leads"]), 1)
                self.assertEqual(payload["leads"][0]["company"], "Aura Skin Clinic")
                self.assertEqual(payload["leads"][0]["email"], "hello@auraskin.id")
                self.assertNotIn("LEAD_DATA_START", clean_md)

                # Verify Web UI JSON + CSV endpoints
                server = MarketScoutWebServer(("127.0.0.1", 0), base_config=cfg)
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{port}"
                    with urllib.request.urlopen(f"{base}/api/reports/{report_path.name}") as r:
                        self.assertEqual(r.status, 200)
                        rep = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(rep["report_type"], "clients")
                        self.assertEqual(len(rep["leads"]), 1)
                        self.assertNotIn("LEAD_DATA_START", rep["content"])

                    with urllib.request.urlopen(f"{base}/api/reports/{report_path.name}?format=csv") as r:
                        self.assertEqual(r.status, 200)
                        self.assertIn("text/csv", r.headers.get("Content-Type", ""))
                        csv_body = r.read().decode("utf-8")
                        self.assertIn("Aura Skin Clinic", csv_body)
                        self.assertIn("hello@auraskin.id", csv_body)
                finally:
                    server.shutdown()
                    server.server_close()
            finally:
                os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
