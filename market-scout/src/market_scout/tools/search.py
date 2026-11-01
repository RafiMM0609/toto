"""Web search and data gathering tools with randomized polite delay and microsecond jitter."""

import time
import random
import logging
from typing import List, Dict, Any, Tuple, Optional, Callable

logger = logging.getLogger(__name__)


class SearchTool:
    """Robust search tool with rate-limiting protection, randomized microsecond jitter, and provenance tracking."""

    def __init__(
        self,
        engine: str = "duckduckgo",
        max_results: int = 6,
        min_delay: float = 2.5,
        max_delay: float = 5.5,
    ):
        self.engine = engine
        self.max_results = max_results
        self.min_delay = min_delay
        self.max_delay = max_delay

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
            # Apply polite randomized jitter delay between requests (skip before first request)
            if idx > 1:
                # Random float generates natural microsecond-level variance (e.g. 3.481923s)
                jitter_delay = random.uniform(self.min_delay, self.max_delay)
                total_delay_spent += jitter_delay

                if progress_callback:
                    progress_callback(
                        f"⏳ Polite rate-limit delay: resting {jitter_delay:.3f}s before query [{idx}/{len(queries)}]..."
                    )
                time.sleep(jitter_delay)

            if progress_callback:
                progress_callback(f"🔍 [{idx}/{len(queries)}] Scraping signal: '{q}'")

            results, error = self._search_single(q)
            if error:
                failures.append({"query": q, "error": error})
            else:
                successful_queries += 1
                all_results.extend(results)

        metadata = {
            "total_queries_attempted": len(queries),
            "successful_queries": successful_queries,
            "failed_queries": len(failures),
            "total_delay_seconds": round(total_delay_spent, 3),
            "is_live_data": successful_queries > 0,
            "failures": failures,
        }
        return all_results, metadata

    def _search_single(self, query: str) -> Tuple[List[Dict[str, str]], str]:
        """Perform a single search query with automatic retry on rate-limit."""
        if self.engine == "mock":
            return self._explicit_test_mock(query), ""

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
                # Check for rate limit or 202/429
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
