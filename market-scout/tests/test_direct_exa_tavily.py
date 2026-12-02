"""Unit & integration tests for Direct API native tool-calling with Exa AI + Tavily AI."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from market_scout.agents.scout import ScoutAgent
from market_scout.config import ACPConfig, AppConfig, LLMConfig, MarketConfig, SearchConfig
from market_scout.llm.client import UniversalLLMClient
from market_scout.tools.search import SearchTool
from market_scout.ui.web import _sanitize_config


class TestExaTavilyConfigAndSearchTool(unittest.TestCase):
    def test_search_config_auto_detection(self) -> None:
        old_env = os.environ.copy()
        try:
            os.environ.pop("EXA_API_KEY", None)
            os.environ.pop("TAVILY_API_KEY", None)
            self.assertEqual(SearchConfig(engine="auto").get_effective_engine(), "duckduckgo")
            self.assertEqual(SearchConfig(engine="auto", exa_api_key="your_exa_api_key_here").get_effective_engine(), "duckduckgo")
            self.assertEqual(SearchConfig(engine="auto", exa_api_key="exa-real-key").get_effective_engine(), "exa")
            self.assertEqual(SearchConfig(engine="auto", tavily_api_key="tvly-real-key").get_effective_engine(), "tavily")
            self.assertEqual(
                SearchConfig(engine="auto", exa_api_key="exa-real-key", tavily_api_key="tvly-real-key").get_effective_engine(),
                "exa+tavily",
            )
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_sanitize_config_redacts_exa_key(self) -> None:
        cfg = AppConfig(
            search=SearchConfig(exa_api_key="exa-super-secret-value", tavily_api_key="tvly-super-secret-value"),
        )
        sanitized = json.dumps(_sanitize_config(cfg))
        self.assertNotIn("exa-super-secret-value", sanitized)
        self.assertNotIn("tvly-super-secret-value", sanitized)
        data = json.loads(sanitized)
        self.assertTrue(data["search"]["has_exa_key"])
        self.assertTrue(data["search"]["has_tavily_key"])
        self.assertEqual(data["search"]["engine"], "exa+tavily")

    def test_search_tool_exa_tavily_routing_dedupe_and_extract_fallback(self) -> None:
        tool = SearchTool(engine="exa+tavily", exa_api_key="exa-k", tavily_api_key="tvly-k")

        def fake_post(url: str, json: dict = None, headers: dict = None):
            resp = MagicMock()
            resp.status_code = 200
            if url == "https://api.exa.ai/search":
                resp.json.return_value = {
                    "results": [
                        {
                            "title": "Cursor Pricing",
                            "url": "https://cursor.com/pricing",
                            "publishedDate": "2026-10-01",
                            "highlights": ["Pro plan is $20/mo with usage limits."],
                        }
                    ]
                }
            elif url == "https://api.tavily.com/search":
                resp.json.return_value = {
                    "results": [
                        {
                            "title": "Cursor Pricing Duplicate",
                            "url": "https://cursor.com/pricing/",
                            "content": "Duplicate URL should be deduped.",
                        },
                        {
                            "title": "Reddit Cursor Complaints",
                            "url": "https://reddit.com/r/cursor/comments/1",
                            "published_date": "2026-11-15",
                            "content": "Users complain about fast-request throttling.",
                        },
                    ]
                }
            elif url == "https://api.exa.ai/contents":
                resp.status_code = 500
                resp.text = "Exa contents temporarily unavailable"
            elif url == "https://api.tavily.com/extract":
                resp.json.return_value = {
                    "results": [
                        {
                            "url": "https://cursor.com/pricing",
                            "title": "Cursor Pricing",
                            "raw_content": "Full pricing table: Hobby Free, Pro $20/mo, Business $40/user/mo.",
                        }
                    ]
                }
            return resp

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        with patch("market_scout.tools.search.httpx.Client", return_value=mock_client):
            # Auto mode with Exa returning < 3 results supplements with Tavily and deduplicates URLs
            results, err, used = tool.search("cursor pricing 2026", provider="auto", max_results=6)
            self.assertEqual(err, "")
            self.assertEqual(used, "exa+tavily")
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["source_engine"], "exa")
            self.assertEqual(results[1]["source_engine"], "tavily")

            # Extract page falls back from Exa /contents (HTTP 500) to Tavily /extract
            page, p_err, p_used = tool.extract_page("https://cursor.com/pricing")
            self.assertEqual(p_err, "")
            self.assertEqual(p_used, "tavily")
            self.assertIn("Pro $20/mo", page["content"])


class TestDirectAgenticScoutLoop(unittest.TestCase):
    def test_llm_run_with_tools_parallel_and_budget(self) -> None:
        client = UniversalLLMClient(LLMConfig(api_key="test-key"))

        tc1 = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="web_search", arguments=json.dumps({"query": "cursor complaints"})),
        )
        tc2 = SimpleNamespace(
            id="call_2",
            function=SimpleNamespace(name="fetch_page", arguments=json.dumps({"url": "https://cursor.com/pricing"})),
        )
        tc3_over_budget = SimpleNamespace(
            id="call_3",
            function=SimpleNamespace(name="web_search", arguments=json.dumps({"query": "extra query"})),
        )

        turn1_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc1, tc2, tc3_over_budget]))],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50),
        )
        turn2_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Final intelligence packet.", tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=400, completion_tokens=150),
        )

        client.client.chat.completions.create = MagicMock(side_effect=[turn1_resp, turn2_resp])

        executed = []

        def fake_exec(name: str, args: dict) -> str:
            executed.append((name, args))
            return json.dumps({"ok": True, "tool": name})

        text, meta = client.run_with_tools(
            messages=[{"role": "user", "content": "Research"}],
            tools=[{"type": "function", "function": {"name": "web_search"}}],
            tool_executor=fake_exec,
            max_turns=4,
            max_tool_calls=2,
        )
        self.assertEqual(text, "Final intelligence packet.")
        self.assertEqual(meta["turns"], 2)
        self.assertEqual(meta["tool_calls_count"], 2)
        self.assertEqual(len(executed), 2)
        self.assertEqual(client.get_cumulative_tokens(), (600, 200))

    def test_scout_direct_agentic_and_fallback(self) -> None:
        market_cfg = MarketConfig(
            niche="AI Coding Agents",
            target_audience="Software engineers",
            competitors=["Cursor", "Windsurf"],
            keywords=["ai ide pricing"],
        )
        llm_cfg = LLMConfig(api_key="test-key")
        search_cfg = SearchConfig(
            engine="auto",
            exa_api_key="exa-key",
            tavily_api_key="tvly-key",
            direct_agentic=True,
            direct_max_tool_calls=6,
            direct_max_turns=4,
            min_delay_seconds=0.0,
            max_delay_seconds=0.0,
        )
        acp_cfg = ACPConfig(workflow_mode="direct")
        llm_client = UniversalLLMClient(llm_cfg)

        scout = ScoutAgent(market_cfg, llm_cfg, search_cfg, llm_client, acp_cfg=acp_cfg)
        scout.search_tool.search = MagicMock(
            return_value=(
                [{
                    "title": "Cursor Pricing",
                    "link": "https://cursor.com/pricing",
                    "snippet": "Pro $20/mo",
                    "published": "2026-11-01",
                    "query": "Cursor pricing 2026",
                    "source_engine": "exa",
                }],
                "",
                "exa",
            )
        )
        scout.search_tool.extract_page = MagicMock(
            return_value=(
                {"url": "https://cursor.com/pricing", "title": "Cursor Pricing", "content": "Pro $20/mo with limits."},
                "",
                "tavily",
            )
        )

        def fake_run_with_tools(messages, tools, tool_executor, **kwargs):
            r1 = tool_executor("web_search", {"query": "Cursor pricing 2026", "engine": "exa"})
            r2 = tool_executor("fetch_page", {"url": "https://cursor.com/pricing"})
            self.assertIn("Cursor Pricing", r1)
            self.assertIn("Pro $20/mo", r2)
            return (
                "1. Competitor Moves\nCursor Pro is $20/mo.\n"
                "```scout-evidence\n"
                '[{"url":"https://cursor.com/pricing","excerpt":"Pro $20/mo with limits.","claim":"Pro is $20/mo","competitor":"Cursor","published":"2026-11-01","tool":"exa"}]\n'
                "```",
                {"turns": 2, "tool_calls_count": 2},
            )

        llm_client.run_with_tools = MagicMock(side_effect=fake_run_with_tools)
        events = []
        packet, meta = scout.run(event_callback=events.append)

        self.assertEqual(meta["engine_used"], "direct-exa+tavily")
        self.assertEqual(meta["websearch_calls"], 1)
        self.assertEqual(meta["webfetch_calls"], 1)
        self.assertEqual(meta["exa_calls"], 1)
        self.assertEqual(meta["tavily_calls"], 1)
        self.assertTrue(meta["is_live_data"])
        self.assertIn("DATA INTEGRITY STATUS (Direct Agentic Research via EXA+TAVILY)", packet)
        self.assertEqual(sum(1 for e in events if e["type"] == "tool_call"), 2)

        # Fallback to static legacy batch when tool-calling raises an error
        llm_client.run_with_tools = MagicMock(side_effect=RuntimeError("Model does not support tool calls"))
        llm_client.generate = MagicMock(return_value="Static batch summary")
        scout.search_tool.max_results = 1
        scout.search_cfg.max_queries = 1
        fb_events = []
        fb_packet, fb_meta = scout.run(event_callback=fb_events.append)
        self.assertIn("Static batch summary", fb_packet)
        self.assertEqual(fb_meta["engine_used"], "exa+tavily")
        self.assertTrue(any(e["type"] == "warning" and "Direct Agentic Scout failed" in e["message"] for e in fb_events))


if __name__ == "__main__":
    unittest.main()
