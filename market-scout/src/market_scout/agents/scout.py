"""Agent 1: The Scout - Deep 10-Vector Data Gathering with Polite Microsecond Delays."""

import json
from typing import Dict, List, Any, Tuple, Optional, Callable
from ..config import MarketConfig, LLMConfig, SearchConfig
from ..llm.client import UniversalLLMClient
from ..tools.search import SearchTool


class ScoutAgent:
    """The Scout gathers deep market intelligence across 10 distinct search vectors."""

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

    def resolve_competitors(self, progress_callback: Optional[Callable[[str], None]] = None) -> List[str]:
        """
        Dynamically discover top competitors for the niche if not provided or empty.
        Prevents static hardcoded competitor leakage when niche is changed.
        """
        comps = self.market_cfg.get_effective_competitors()
        if comps:
            return comps

        if progress_callback:
            progress_callback(f"🔎 Auto-discovering top direct competitors for niche: '{self.market_cfg.niche}'...")

        prompt = f"""Identify the top 3 to 4 direct, real-world competitor products or services for:
Niche: {self.market_cfg.niche}
Geography: {self.market_cfg.geography}
Target Audience: {self.market_cfg.target_audience}

Return a comma-separated list of ONLY their brand/product names, without numbers, bullets, or extra text.
Example format: BrandA, BrandB, BrandC"""

        try:
            resp = self.llm_client.generate(
                prompt=prompt,
                system_prompt="You are a market intelligence researcher. Return ONLY comma-separated brand names.",
                model=self.model,
                temperature=0.1,
                max_tokens=60,
            )
            discovered = [c.strip() for c in resp.split(",") if c.strip() and len(c.strip()) < 40]
            if discovered:
                if progress_callback:
                    progress_callback(f"✓ Dynamically identified competitors: {', '.join(discovered)}")
                self.market_cfg.competitors = discovered
                return discovered
        except Exception as e:
            if progress_callback:
                progress_callback(f"⚠️ Auto-discovery fallback: {e}")

        fallback = [self.market_cfg.niche]
        self.market_cfg.competitors = fallback
        return fallback

    def build_deep_queries(self, comps: Optional[List[str]] = None) -> List[str]:
        """Construct up to 10 prioritized multi-vector intelligence queries."""
        if comps is None:
            comps = self.market_cfg.competitors
        niche = self.market_cfg.niche
        keywords = self.market_cfg.keywords

        primary_comp = comps[0] if comps else niche
        secondary_comp = comps[1] if len(comps) > 1 else primary_comp

        # 10 Multi-vector search queries designed for diverse footprint & rich signal
        candidate_queries = [
            # Vector 1: Reddit Real Consumer Grievances
            f'site:reddit.com "{primary_comp}" complaints OR problems',
            # Vector 2: Reddit Churn & Migration Signals
            f'site:reddit.com "{primary_comp}" alternative "switched to"',
            # Vector 3: B2B Review Platforms (G2, Trustpilot, Capterra)
            f'"{primary_comp}" site:trustpilot.com OR site:g2.com review 1 star 2 star',
            # Vector 4: Pricing Shock & Subscription Cancellation
            f'"{primary_comp}" pricing increase "too expensive" OR "cancel subscription"',
            # Vector 5: Missing or Discontinued Features
            f'"{primary_comp}" missing features broken bugs 2026',
            # Vector 6: Secondary Competitor Vulnerabilities
            f'site:reddit.com "{secondary_comp}" pricing review complaints',
            # Vector 7: Niche Real Pain Points
            f'"{niche}" site:reddit.com pain points frustrations',
            # Vector 8: Market Demand & Tool Comparison
            f'"{niche}" best tools comparison 2026',
            # Vector 9: Custom Focus Keyword
            (keywords[0] if keywords else f'"{niche}" emerging trends 2026'),
            # Vector 10: Industry Disruption & Future Outlook
            (keywords[1] if len(keywords) > 1 else f'"{niche}" market growth challenges 2026'),
        ]

        # Limit to configured max_queries
        return candidate_queries[: self.search_cfg.max_queries]

    def run(self, progress_callback: Optional[Callable[[str], None]] = None) -> Tuple[str, Dict[str, Any]]:
        """
        Execute deep 10-query search with randomized polite delays.
        Returns:
            (packet_text, metadata)
        """
        comps = self.resolve_competitors(progress_callback=progress_callback)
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

        # LLM Prompt for Signal Extraction & Strict Anti-Hallucination
        system_prompt = (
            "You are 'The Scout', an elite market intelligence researcher. "
            "CRITICAL INTEGRITY DIRECTIVE: You MUST NEVER invent fake quotes, fabricated pricing, or non-existent URLs. "
            "If evidence for a specific topic is missing from the search excerpts, explicitly state 'No verified evidence found'. "
            "Discard PR spin, affiliate promotions, and marketing hype. Focus exclusively on raw customer friction."
        )

        data_provenance_header = (
            f"DATA INTEGRITY STATUS (Deep 10-Vector Scan):\n"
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

{data_provenance_header}

=== RAW EVIDENCE EXCERPTS ({len(raw_results)} SNIPPETS ACROSS {len(queries)} VECTORS) ===
{snippets_text}
=== END RAW EXCERPTS ===

TASK:
Synthesize this into a structured 'High-Signal Market Intelligence Packet'.
Group findings into:
1. Competitor Moves & Vulnerabilities (pricing friction, feature complaints, customer drop-offs)
2. Voice of Customer / Unmet Needs (verbatim user frustrations from forums/Reddit)
3. Emerging Market & Trend Signals (macro/tech/consumer shifts)
4. Audit Trail (valid URLs and sources directly mentioned above)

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
