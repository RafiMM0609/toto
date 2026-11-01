"""Web search and data gathering tools supporting Tavily AI and DuckDuckGo."""

import time
import random
import logging
import httpx
from typing import List, Dict, Any, Tuple, Optional, Callable

logger = logging.getLogger(__name__)


class SearchTool:
    """
    Robust multi-engine search tool.
    Supports Tavily AI (official developer API, unaffected by ISP blocks) and DuckDuckGo (free scraper).
    """

    def __init__(
        self,
        engine: str = "duckduckgo",
        max_results: int = 6,
        min_delay: float = 2.5,
        max_delay: float = 5.5,
        tavily_api_key: str = "",
    ):
        self.engine = engine.lower()
        self.max_results = max_results
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.tavily_api_key = tavily_api_key.strip()

        # If using Tavily API, rate limits are generous and don't need excessive jitter
        if self.engine == "tavily":
            self.min_delay = min(self.min_delay, 0.8)
            self.max_delay = min(self.max_delay, 1.8)

    def search_batch(
        self,
        queries: List[str],
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """
        Execute multiple search queries with human-like randomized delays.
        Returns:
            (results, metadata) where metadata tracks provenance, query stats, and delay metrics.
        """
        all_results = []
        failures = []
        successful_queries = 0
        total_delay_spent = 0.0

        for idx, q in enumerate(queries, 1):
            if idx > 1:
                jitter_delay = random.uniform(self.min_delay, self.max_delay)
                total_delay_spent += jitter_delay

                if progress_callback:
                    engine_label = "Tavily AI" if self.engine == "tavily" else "DuckDuckGo"
                    progress_callback(
                        f"⏳ [{engine_label}] Polite delay: resting {jitter_delay:.3f}s before query [{idx}/{len(queries)}]..."
                    )
                time.sleep(jitter_delay)

            if progress_callback:
                engine_badge = "[Tavily AI]" if self.engine == "tavily" else "[DuckDuckGo]"
                progress_callback(f"🔍 {engine_badge} [{idx}/{len(queries)}] Scraping: '{q}'")

            results, error = self._search_single(q)
            if error:
                failures.append({"query": q, "error": error})
            else:
                successful_queries += 1
                all_results.extend(results)

        metadata = {
            "engine_used": self.engine,
            "total_queries_attempted": len(queries),
            "successful_queries": successful_queries,
            "failed_queries": len(failures),
            "total_delay_seconds": round(total_delay_spent, 3),
            "is_live_data": successful_queries > 0,
            "failures": failures,
        }
        return all_results, metadata

    def _search_single(self, query: str) -> Tuple[List[Dict[str, str]], str]:
        """Perform search query via configured engine."""
        if self.engine == "mock":
            return self._explicit_test_mock(query), ""

        if self.engine == "tavily" and self.tavily_api_key:
            return self._search_tavily(query)

        return self._search_ddgs(query)

    def _search_tavily(self, query: str) -> Tuple[List[Dict[str, str]], str]:
        """Query Tavily AI search API."""
        try:
            payload = {
                "api_key": self.tavily_api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": self.max_results,
                "include_raw_content": False,
                "time_range": "year",
            }
            with httpx.Client(timeout=15.0) as client:
                resp = client.post("https://api.tavily.com/search", json=payload)
                if resp.status_code != 200:
                    err_info = resp.text[:150]
                    return [], f"Tavily API HTTP {resp.status_code}: {err_info}"

                data = resp.json()
                results = []
                for item in data.get("results", []):
                    title = item.get("title", "").strip()
                    snippet = item.get("content", "").strip()
                    link = item.get("url", "").strip()
                    if title and snippet:
                        results.append({
                            "title": title,
                            "snippet": snippet,
                            "link": link,
                            "query": query,
                        })

                if not results:
                    return [], f"Zero search results returned by Tavily for '{query}'"
                return results, ""

        except Exception as e:
            return [], f"Tavily search failed for '{query}': {str(e)}"

    def _search_ddgs(self, query: str) -> Tuple[List[Dict[str, str]], str]:
        """Query DuckDuckGo scraper with rate-limit and ISP certificate error handling."""
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            try:
                try:
                    from ddgs import DDGS
                except ImportError:
                    from duckduckgo_search import DDGS

                results = []
                with DDGS(timeout=10) as ddgs:
                    raw_results = list(ddgs.text(query, max_results=self.max_results))
                    for item in raw_results:
                        title = item.get("title", "").strip()
                        snippet = item.get("body", "").strip()
                        link = item.get("href", "").strip()
                        if title and snippet:
                            results.append({
                                "title": title,
                                "snippet": snippet,
                                "link": link,
                                "query": query,
                            })

                if not results:
                    return [], f"Zero search results returned for '{query}'"
                return results, ""

            except Exception as e:
                err_str = str(e)

                # Check for Indonesian ISP DNS hijacking (Internet Positif / IOH interception)
                if "ioh.co.id" in err_str or "certificate" in err_str:
                    friendly_err = (
                        "Indonesian ISP blocked DuckDuckGo (DNS Hijacked to *.ioh.co.id). "
                        "Recommendation: Add TAVILY_API_KEY in .env to bypass ISP filtering completely."
                    )
                    logger.warning(friendly_err)
                    return [], friendly_err

                is_rate_limit = "202" in err_str or "429" in err_str or "ratelimit" in err_str.lower()
                if is_rate_limit and attempt < max_attempts:
                    cool_down = random.uniform(8.0, 12.0)
                    logger.warning(f"Rate limit signal detected. Cooling down for {cool_down:.2f}s before retry...")
                    time.sleep(cool_down)
                    continue

                err_msg = f"Search failed for '{query}': {err_str}"
                logger.warning(err_msg)
                return [], err_msg

        return [], f"Exhausted search attempts for '{query}'"

    def _explicit_test_mock(self, query: str) -> List[Dict[str, str]]:
        """Explicit mock used ONLY for local unit testing, strictly watermarked."""
        return [
            {
                "title": f"[OFFLINE TEST DATA] Market Signal for {query}",
                "snippet": f"SIMULATED TEST SNIPPET: Observed discussion for '{query}'. This is synthetic test data.",
                "link": "https://test.internal.mock/synthetic-data",
                "query": query,
            }
        ]
