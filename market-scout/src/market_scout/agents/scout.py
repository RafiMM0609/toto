"""Agent 1: The Scout - Deep Multi-Vector Data Gathering with Polite Microsecond Delays."""

import json
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional, Callable
from ..config import MarketConfig, LLMConfig, SearchConfig
from ..llm.client import UniversalLLMClient
from ..tools.search import SearchTool


class ScoutAgent:
    """The Scout gathers deep market intelligence across multiple distinct search vectors."""

    def __init__(
        self,
        market_cfg: MarketConfig,
        llm_cfg: LLMConfig,
        search_cfg: SearchConfig,
        llm_client: UniversalLLMClient,
    ):
        self.market_cfg = market_cfg
        self.llm_cfg = llm_cfg
        self.search_cfg = search_cfg
        self.search_tool = SearchTool(
            engine=search_cfg.get_effective_engine(),
            max_results=search_cfg.max_results_per_query,
            min_delay=search_cfg.min_delay_seconds,
            max_delay=search_cfg.max_delay_seconds,
            tavily_api_key=search_cfg.get_tavily_api_key(),
        )
        self.llm_client = llm_client
        self.model = llm_cfg.get_model_for_agent("scout")

    def prepare_market_context(self, progress_callback: Optional[Callable[[str], None]] = None) -> List[str]:
        """
        Zero-Config Autonomous Profiling:
        If target_audience, competitors, or keywords are omitted,
        The Scout automatically discovers and infers them using AI so the user
        only needs to specify the 'niche' without manual configuration overhead.
        """
        needs_audience = not bool(self.market_cfg.target_audience.strip())
        needs_comps = not bool(self.market_cfg.get_effective_competitors())
        needs_keywords = not bool(self.market_cfg.keywords)

        if not (needs_audience or needs_comps or needs_keywords):
            # Everything already provided manually
            return self.market_cfg.get_effective_competitors()

        if progress_callback:
            progress_callback(f"🧠 Zero-Config Auto-Profiling for niche: '{self.market_cfg.niche}'...")

        current_year = datetime.now().year
        prompt = f"""You are a senior market intelligence director operating in {current_year}.
A business owner has specified the following target market or subject product:
- Target / Niche: '{self.market_cfg.niche}'
- Geography: '{self.market_cfg.geography}'

CRITICAL PARADIGM & CLASSIFICATION DIRECTIVES:
1. Modern Digital Ecosystem & Anti-Legacy Heuristic ({current_year}):
   - DO NOT anchor modern digital tools to obsolete 2010-2020 incumbents unless explicitly requested. Benchmark modern products against their TRUE peer group in today's tech ecosystem:
     • Open-Source AI, Local Agents & Dev Harnesses: If the product is an open-source tool, agentic harness, open-weight model, or developer framework (e.g., 'Open Code', 'DeepSeek Harness', 'Hermes' / 'Nous Hermes', 'OpenHands', 'Aider', 'Continue.dev', 'Ollama', 'vLLM', 'LM-Eval-Harness'), DO NOT benchmark against irrelevant closed-source generic SaaS. Benchmark directly against relevant open-source and open-weight peers (e.g., DeepSeek v4.1 / Coder, Qwen-Coder, Nous Hermes, OpenHands, Continue.dev, Aider, vLLM, Ollama, SWE-agent, Inspect AI).
     • Web Portfolios & Creative Sites: If the target is a modern web portfolio, personal site, or developer showcase, DO NOT compare to legacy monolithic CMS (WordPress, Wix, Weebly, Joomla) or legacy static galleries (Behance, Dribbble). Compare to modern design, bento, and creator platforms (e.g., Bento.me, Framer, ReadCV, Contra, Layers, v0, Lovable).
     • Autonomous Agentic Systems & AI: If the product is an autonomous agent or AI companion (e.g., 'Muse Agent' / 'Meet Muse'), DO NOT classify it as legacy 2022 copywriting SaaS (Jasper, Copy.ai). Benchmark against modern agentic peers (Claude Fable 5.5 / Duet, Grok Bot/Agent, OpenAI Dot/Operator).
     • Developer Tools & Code Intelligence: Benchmark against modern tools (Cursor, Windsurf, Zed, Bolt.new, Supabase) rather than obsolete legacy IDEs or generic text editors.
     • Modern Productivity & Workspaces: Benchmark against modern apps (Linear, Notion, Raycast, Obsidian) rather than legacy tools (Jira, Evernote).
2. Product vs. Niche Disambiguation:
   - If the input is a specific product, brand, or project name (e.g., 'Muse Agent', 'DeepSeek Harness', 'Hermes', 'Bento', etc.), identify its primary architectural class and benchmark it directly against its true modern peer competitors in {current_year}.

Analyze this target and return a valid JSON object with the missing intelligence profile:
1. "target_audience": A sharp 1-sentence profile of the ideal buyer persona and their core frustration in {current_year}.
2. "competitors": An array of the top 3 to 4 real-world direct competitor brand or product names in the modern {current_year} market.
3. "keywords": An array of 3 distinct search phrases potential buyers use to find alternatives or reviews.

Return ONLY a valid JSON object:
{{
  "target_audience": "...",
  "competitors": ["Competitor1", "Competitor2", "Competitor3"],
  "keywords": ["search phrase 1", "search phrase 2", "search phrase 3"]
}}"""

        try:
            raw_resp = self.llm_client.generate(
                prompt=prompt,
                system_prompt="You are a market researcher. Return JSON only.",
                model=self.model,
                temperature=0.2,
                max_tokens=10000,
            )
            import re
            match = re.search(r"\{.*\}", raw_resp, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                if needs_audience and data.get("target_audience"):
                    self.market_cfg.target_audience = str(data["target_audience"]).strip()

                if needs_comps and data.get("competitors"):
                    self.market_cfg.competitors = [str(c).strip() for c in data["competitors"] if str(c).strip()]

                if needs_keywords and data.get("keywords"):
                    self.market_cfg.keywords = [str(k).strip() for k in data["keywords"] if str(k).strip()]

                if progress_callback:
                    comps_str = ", ".join(self.market_cfg.competitors)
                    progress_callback(f"   ✓ Inferred Audience : {self.market_cfg.target_audience}")
                    progress_callback(f"   ✓ Found Competitors : {comps_str}")
                    progress_callback(f"   ✓ Generated Queries : {', '.join(self.market_cfg.keywords)}")

        except Exception as e:
            if progress_callback:
                progress_callback(f"⚠️ Auto-profiling fallback: {e}")

        # Ensure competitors has at least a fallback
        if not self.market_cfg.competitors:
            self.market_cfg.competitors = [self.market_cfg.niche]

        return self.market_cfg.competitors

    def build_deep_queries(self, comps: Optional[List[str]] = None) -> List[str]:
        """Construct prioritized multi-vector intelligence queries."""
        if comps is None:
            comps = self.market_cfg.competitors
        niche = self.market_cfg.niche
        keywords = self.market_cfg.keywords

        primary_comp = comps[0] if comps else niche
        secondary_comp = comps[1] if len(comps) > 1 else primary_comp
        current_year = datetime.now().year

        # Multi-vector search queries designed for diverse footprint & rich signal (Strictly filtered by current_year)
        candidate_queries = [
            # Vector 1: Reddit Real Consumer Grievances
            f'site:reddit.com "{primary_comp}" complaints OR problems {current_year}',
            # Vector 2: Reddit Churn & Migration Signals
            f'site:reddit.com "{primary_comp}" alternative OR "switched to" {current_year}',
            # Vector 3: B2B Review Platforms (G2, Trustpilot, Capterra)
            f'"{primary_comp}" site:trustpilot.com OR site:g2.com review 1 star 2 star {current_year}',
            # Vector 4: Pricing Shock & Subscription Cancellation
            f'"{primary_comp}" pricing increase "too expensive" OR "cancel subscription" {current_year}',
            # Vector 5: Missing or Discontinued Features
            f'"{primary_comp}" missing features broken bugs {current_year}',
            # Vector 6: Secondary Competitor Vulnerabilities
            f'site:reddit.com "{secondary_comp}" pricing review complaints {current_year}',
            # Vector 7: Niche Real Pain Points
            f'"{niche}" site:reddit.com pain points frustrations {current_year}',
            # Vector 8: Market Demand & Tool Comparison
            f'"{niche}" best tools comparison {current_year}',
            # Vector 9: Custom Focus Keyword
            (keywords[0] if keywords else f'"{niche}" emerging trends {current_year}'),
            # Vector 10: Industry Disruption & Future Outlook
            (keywords[1] if len(keywords) > 1 else f'"{niche}" market growth challenges {current_year}'),
            # Vector 11: Hacker News Community Sentiment & Technical Critique
            f'site:news.ycombinator.com "{primary_comp}" alternative OR pricing OR complaints {current_year}',
            # Vector 12: GitHub Issues Bug Reports & Engineering Friction
            f'site:github.com "{primary_comp}" issues "bug" OR "broken" OR "not working" {current_year}',
            # Vector 13: Engineering Migration Post-Mortems & Enterprise Defection
            f'"{primary_comp}" "why we switched" OR "why we left" OR "migrated away from" {current_year}',
        ]

        # Limit to configured max_queries
        return candidate_queries[: self.search_cfg.max_queries]

    def run(self, progress_callback: Optional[Callable[[str], None]] = None) -> Tuple[str, Dict[str, Any]]:
        """
        Execute deep multi-vector search with randomized polite delays.
        Returns:
            (packet_text, metadata)
        """
        comps = self.prepare_market_context(progress_callback=progress_callback)
        queries = self.build_deep_queries(comps)
        if progress_callback:
            progress_callback(f"📋 Formulated {len(queries)} deep intelligence search vectors.")

        # Collect raw snippets across all queries with random microsecond delays
        raw_results, search_meta = self.search_tool.search_batch(
            queries=queries,
            progress_callback=progress_callback,
        )

        # Format collected search results for the LLM
        formatted_snippets = []
        for idx, item in enumerate(raw_results, 1):
            formatted_snippets.append(
                f"[{idx}] Source Query: {item['query']}\n"
                f"Title: {item['title']}\n"
                f"Excerpt: {item['snippet']}\n"
                f"URL: {item['link']}\n"
            )

        snippets_text = "\n---\n".join(formatted_snippets) if formatted_snippets else "[Zero search snippets returned]"

        now_dt = datetime.now()
        current_date_str = now_dt.strftime("%B %d, %Y")
        current_year = now_dt.year

        # LLM Prompt for Signal Extraction & Strict Anti-Hallucination
        system_prompt = (
            "You are 'The Scout', an elite market intelligence researcher. "
            f"TEMPORAL GROUNDING: Today's date is {current_date_str} (Operating Year: {current_year}). "
            "CRITICAL INTEGRITY DIRECTIVE: You MUST NEVER invent fake quotes, fabricated pricing, or non-existent URLs. "
            "If evidence for a specific topic is missing from the search excerpts, explicitly state 'No verified evidence found'. "
            f"TEMPORAL RELEVANCE: Distinguish between active {current_year} developments and older historical excerpts (from 2025 or earlier). "
            "If older excerpts appear, explicitly tag them with their publication year so downstream analysts treat them as historical baseline rather than current breaking news. "
            "Discard PR spin, affiliate promotions, and marketing hype. Focus exclusively on raw customer friction."
        )

        data_provenance_header = (
            f"DATA INTEGRITY STATUS (Deep {search_meta['total_queries_attempted']}-Vector Scan):\n"
            f"- Total Search Vectors: {search_meta['total_queries_attempted']}\n"
            f"- Successful Live Queries: {search_meta['successful_queries']}\n"
            f"- Failed/Blocked Queries: {search_meta['failed_queries']}\n"
            f"- Total Polite Delay Spent: {search_meta['total_delay_seconds']}s\n"
            f"- Is Live Data Provenance: {search_meta['is_live_data']}\n"
            f"- Total Evidence Excerpts Ingested: {len(raw_results)}\n"
        )

        user_prompt = f"""Target Market Profile:
- Niche: {self.market_cfg.niche}
- Target Audience: {self.market_cfg.target_audience}
- Tracked Competitors: {', '.join(self.market_cfg.competitors)}
- Geography: {self.market_cfg.geography}
- Operating Date: {current_date_str} (Focus on active {current_year} friction and market realities)

{data_provenance_header}

=== RAW EVIDENCE EXCERPTS ({len(raw_results)} SNIPPETS ACROSS {len(queries)} VECTORS) ===
{snippets_text}
=== END RAW EXCERPTS ===

TASK:
Synthesize this into a structured 'High-Signal Market Intelligence Packet'.
Group findings into:
1. Competitor Moves & Vulnerabilities (pricing friction, feature complaints, customer drop-offs in {current_year})
2. Voice of Customer / Unmet Needs (verbatim user frustrations from forums/Reddit)
3. Emerging Market & Trend Signals (macro/tech/consumer shifts in {current_year})
4. Audit Trail (valid URLs and sources directly mentioned above, annotated with their detected dates)

Rule: Be brutal, precise, and completely objective.
"""

        summary_packet = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model=self.model,
            temperature=0.2,
        )

        full_packet = f"{data_provenance_header}\n\n{summary_packet}"
        return full_packet, search_meta
