"""Web search and page extraction tools supporting Exa AI, Tavily AI, and DuckDuckGo."""

import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


class SearchTool:
    """
    Robust multi-engine search and page extraction tool.
    Supports Exa AI (semantic search + clean page contents), Tavily AI (search + URL extract),
    combined Exa+Tavily routing, and DuckDuckGo (free fallback).
    """

    def __init__(
        self,
        engine: str = "duckduckgo",
        max_results: int = 6,
        min_delay: float = 2.5,
        max_delay: float = 5.5,
        tavily_api_key: str = "",
        exa_api_key: str = "",
        serper_api_key: str = "",
        exa_search_type: str = "auto",
        tavily_search_depth: str = "advanced",
    ):
        self.engine = engine.lower()
        self.max_results = max_results
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.tavily_api_key = tavily_api_key.strip()
        self.exa_api_key = exa_api_key.strip()
        self.serper_api_key = serper_api_key.strip()
        self.exa_search_type = (exa_search_type or "auto").strip().lower()
        self.tavily_search_depth = (tavily_search_depth or "advanced").strip().lower()

        # Official developer APIs have generous rate limits and don't need long scraper jitter
        if self.engine in {"exa", "tavily", "exa+tavily", "serper"} or self.serper_api_key:
            self.min_delay = min(self.min_delay, 0.4)
            self.max_delay = min(self.max_delay, 1.0)

    def _engine_label(self, eng: Optional[str] = None) -> str:
        target = (eng or self.engine).lower()
        return {
            "exa": "Exa AI",
            "tavily": "Tavily AI",
            "exa+tavily": "Exa+Tavily",
            "duckduckgo": "DuckDuckGo",
            "mock": "Mock",
        }.get(target, target.upper())

    def search(
        self,
        query: str,
        provider: str = "auto",
        max_results: Optional[int] = None,
    ) -> Tuple[List[Dict[str, str]], str, str]:
        """
        Execute a single search query with smart routing & fallback between Exa and Tavily.
        Returns: (results, error_message, engine_used)
        """
        limit = max(1, min(int(max_results or self.max_results), 12))
        req = (provider or "auto").strip().lower()

        if self.engine == "mock":
            return self._explicit_test_mock(query), "", "mock"

        if req == "exa":
            if self.exa_api_key:
                res, err = self._search_exa(query, max_results=limit)
                if res and not err:
                    return res, "", "exa"
                if self.tavily_api_key:
                    fb_res, fb_err = self._search_tavily(query, max_results=limit)
                    if fb_res and not fb_err:
                        return fb_res, "", "tavily"
                return [], err, "exa"
            if self.tavily_api_key:
                res, err = self._search_tavily(query, max_results=limit)
                return res, err, "tavily"

        if req == "tavily":
            if self.tavily_api_key:
                res, err = self._search_tavily(query, max_results=limit)
                if res and not err:
                    return res, "", "tavily"
                if self.exa_api_key:
                    fb_res, fb_err = self._search_exa(query, max_results=limit)
                    if fb_res and not fb_err:
                        return fb_res, "", "exa"
                return [], err, "tavily"
            if self.exa_api_key:
                res, err = self._search_exa(query, max_results=limit)
                return res, err, "exa"

        if req == "both" and self.exa_api_key and self.tavily_api_key:
            exa_res, exa_err = self._search_exa(query, max_results=max(3, limit // 2 + 1))
            tav_res, tav_err = self._search_tavily(query, max_results=max(3, limit // 2 + 1))
            merged = self._dedupe_results([*exa_res, *tav_res], limit=limit)
            if merged:
                used = "exa+tavily" if (exa_res and tav_res) else ("exa" if exa_res else "tavily")
                return merged, "", used
            return [], f"Exa: {exa_err} | Tavily: {tav_err}", "exa+tavily"

        # Default 'auto' routing based on configured engine
        if self.engine == "exa+tavily":
            if self.exa_api_key:
                exa_res, exa_err = self._search_exa(query, max_results=limit)
                if exa_res and len(exa_res) >= 3:
                    return exa_res, "", "exa"
                if self.tavily_api_key:
                    tav_res, tav_err = self._search_tavily(query, max_results=limit)
                    merged = self._dedupe_results([*exa_res, *tav_res], limit=limit)
                    if merged:
                        used = "exa+tavily" if (exa_res and tav_res) else ("tavily" if tav_res else "exa")
                        return merged, "", used
                    return [], f"Exa: {exa_err} | Tavily: {tav_err}", "exa+tavily"
                return exa_res, exa_err, "exa"
            if self.tavily_api_key:
                res, err = self._search_tavily(query, max_results=limit)
                return res, err, "tavily"

        if self.engine == "exa" and self.exa_api_key:
            res, err = self._search_exa(query, max_results=limit)
            return res, err, "exa"

        if self.engine == "tavily" and self.tavily_api_key:
            res, err = self._search_tavily(query, max_results=limit)
            return res, err, "tavily"

        if self.serper_api_key:
            res, err = self._search_serper(query, max_results=limit)
            if res and not err:
                return res, "", "serper"

        res, err = self._search_ddgs(query)
        return res, err, "duckduckgo"

    def search_places(
        self,
        query: str,
        location: str = "",
        max_results: int = 10,
    ) -> Tuple[List[Dict[str, Any]], str, str]:
        """
        Query Serper.dev Google Maps API for local business discovery.
        Returns: (places_list, error_message, engine_used)
        """
        limit = max(1, min(int(max_results or 10), 20))
        combined_query = f"{query.strip()} {location.strip()}".strip()

        if self.engine == "mock":
            return (
                [
                    {
                        "name": f"Sample Clinic ({location or 'Local'})",
                        "website": "https://example-clinic.test",
                        "phone": "+62 812-3456-7890",
                        "address": f"Jl. Sudirman No. 10, {location or 'Jakarta'}",
                        "rating": 4.7,
                        "rating_count": 128,
                        "category": "Medical Clinic",
                        "maps_url": "https://maps.google.com/?q=Sample+Clinic",
                        "source_engine": "mock-maps",
                    }
                ],
                "",
                "mock-maps",
            )

        if not self.serper_api_key:
            return [], "SERPER_API_KEY not configured", "none"

        try:
            payload: Dict[str, Any] = {"q": combined_query, "num": limit}
            if location and location.strip().lower() not in {"global", "worldwide"}:
                payload["location"] = location.strip()
            headers = {
                "X-API-KEY": self.serper_api_key,
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://google.serper.dev/maps", json=payload, headers=headers)
                if resp.status_code != 200:
                    return [], f"Serper Maps HTTP {resp.status_code}: {resp.text[:150]}", "serper-maps"
                data = resp.json()
                places: List[Dict[str, Any]] = []
                for item in data.get("places", [])[:limit]:
                    name = str(item.get("title") or "").strip()
                    if not name:
                        continue
                    cid = str(item.get("cid") or "").strip()
                    places.append({
                        "name": name,
                        "website": str(item.get("website") or "").strip(),
                        "phone": str(item.get("phoneNumber") or "").strip(),
                        "address": str(item.get("address") or "").strip(),
                        "rating": item.get("rating"),
                        "rating_count": item.get("ratingCount") or item.get("reviewsCount"),
                        "category": str(item.get("category") or item.get("type") or "").strip(),
                        "maps_url": f"https://www.google.com/maps?cid={cid}" if cid else "",
                        "source_engine": "serper-maps",
                    })
                if not places:
                    return [], f"Zero Google Maps results for '{combined_query}'", "serper-maps"
                return places, "", "serper-maps"
        except Exception as exc:
            return [], f"Serper Maps failed for '{combined_query}': {exc}", "serper-maps"

    def _search_serper(self, query: str, max_results: Optional[int] = None) -> Tuple[List[Dict[str, str]], str]:
        """Query Serper.dev Google Web Search API."""
        try:
            payload = {"q": query, "num": max_results or self.max_results}
            headers = {
                "X-API-KEY": self.serper_api_key,
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://google.serper.dev/search", json=payload, headers=headers)
                if resp.status_code != 200:
                    return [], f"Serper HTTP {resp.status_code}: {resp.text[:150]}"
                data = resp.json()
                results: List[Dict[str, str]] = []
                for item in data.get("organic", []):
                    title = str(item.get("title") or "").strip()
                    link = str(item.get("link") or "").strip()
                    snippet = str(item.get("snippet") or "").strip()
                    if link and (title or snippet):
                        results.append({
                            "title": title or link,
                            "snippet": snippet[:1000] or title,
                            "link": link,
                            "published": str(item.get("date") or "").strip()[:20],
                            "query": query,
                            "source_engine": "serper",
                        })
                if not results:
                    return [], f"Zero search results returned by Serper for '{query}'"
                return results, ""
        except Exception as exc:
            return [], f"Serper search failed for '{query}': {exc}"

    def extract_page(self, url: str) -> Tuple[Dict[str, str], str, str]:
        """
        Fetch clean page text for a public URL via Exa /contents or Tavily /extract.
        Returns: (page_dict, error_message, engine_used)
        """
        clean_url = (url or "").strip()
        if not clean_url.startswith(("http://", "https://")):
            return {}, "URL must start with http:// or https://", "none"

        if self.engine == "mock":
            return (
                {
                    "url": clean_url,
                    "title": f"[OFFLINE TEST PAGE] {clean_url}",
                    "content": f"SIMULATED PAGE CONTENT for {clean_url}. Pricing starts at $29/mo.",
                },
                "",
                "mock",
            )

        errors = []
        if self.exa_api_key:
            pages, err = self._fetch_exa_contents([clean_url])
            if pages and not err:
                return pages[0], "", "exa"
            if err:
                errors.append(f"Exa: {err}")

        if self.tavily_api_key:
            pages, err = self._extract_tavily([clean_url])
            if pages and not err:
                return pages[0], "", "tavily"
            if err:
                errors.append(f"Tavily: {err}")

        return {}, " | ".join(errors) or "No extraction API key configured (EXA_API_KEY or TAVILY_API_KEY).", "none"

    @staticmethod
    def _dedupe_results(results: List[Dict[str, str]], limit: int) -> List[Dict[str, str]]:
        seen = set()
        merged: List[Dict[str, str]] = []
        for item in results:
            key = item.get("link", "").strip().rstrip("/").lower()
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(item)
            if len(merged) >= limit:
                break
        return merged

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
        engine_label = self._engine_label()

        for idx, q in enumerate(queries, 1):
            if idx > 1 and self.max_delay > 0:
                jitter_delay = random.uniform(self.min_delay, self.max_delay)
                total_delay_spent += jitter_delay

                if progress_callback:
                    progress_callback(
                        f"⏳ [{engine_label}] Polite delay: resting {jitter_delay:.3f}s before query [{idx}/{len(queries)}]..."
                    )
                time.sleep(jitter_delay)

            if progress_callback:
                progress_callback(f"🔍 [{engine_label}] [{idx}/{len(queries)}] Scraping: '{q}'")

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
        """Perform search query via configured engine (backward-compatible helper)."""
        results, error, _ = self.search(query, provider="auto")
        return results, error

    def _search_exa(self, query: str, max_results: Optional[int] = None) -> Tuple[List[Dict[str, str]], str]:
        """Query Exa AI semantic/auto search API with clean highlights."""
        try:
            payload = {
                "query": query,
                "type": self.exa_search_type,
                "numResults": max_results or self.max_results,
                "contents": {
                    "highlights": {
                        "numSentences": 4,
                        "highlightsPerUrl": 2,
                    }
                },
            }
            headers = {
                "x-api-key": self.exa_api_key,
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://api.exa.ai/search", json=payload, headers=headers)
                if resp.status_code != 200:
                    return [], f"Exa API HTTP {resp.status_code}: {resp.text[:150]}"

                data = resp.json()
                results = []
                for item in data.get("results", []):
                    title = str(item.get("title") or "").strip()
                    link = str(item.get("url") or "").strip()
                    highlights = item.get("highlights") or []
                    if isinstance(highlights, list) and highlights:
                        snippet = " ... ".join(str(h).strip() for h in highlights if str(h).strip())
                    else:
                        snippet = str(item.get("text") or item.get("summary") or "").strip()[:800]
                    published = str(item.get("publishedDate") or "").strip()[:20]
                    if link and (title or snippet):
                        results.append({
                            "title": title or link,
                            "snippet": snippet[:1000] or title,
                            "link": link,
                            "published": published,
                            "query": query,
                            "source_engine": "exa",
                        })

                if not results:
                    return [], f"Zero search results returned by Exa for '{query}'"
                return results, ""

        except Exception as e:
            return [], f"Exa search failed for '{query}': {str(e)}"

    def _fetch_exa_contents(self, urls: List[str]) -> Tuple[List[Dict[str, str]], str]:
        """Retrieve clean page text for URLs via Exa /contents endpoint."""
        try:
            payload = {
                "ids": urls,
                "text": {"maxCharacters": 6000},
            }
            headers = {
                "x-api-key": self.exa_api_key,
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://api.exa.ai/contents", json=payload, headers=headers)
                if resp.status_code != 200:
                    return [], f"Exa contents HTTP {resp.status_code}: {resp.text[:150]}"
                data = resp.json()
                pages = []
                for item in data.get("results", []):
                    content = str(item.get("text") or "").strip()
                    if content:
                        pages.append({
                            "url": str(item.get("url") or urls[0]).strip(),
                            "title": str(item.get("title") or "").strip(),
                            "published": str(item.get("publishedDate") or "").strip()[:20],
                            "content": content[:6000],
                        })
                if not pages:
                    return [], "Exa contents returned empty text"
                return pages, ""
        except Exception as e:
            return [], f"Exa contents failed: {str(e)}"

    def _search_tavily(
        self,
        query: str,
        max_results: Optional[int] = None,
        search_depth: Optional[str] = None,
    ) -> Tuple[List[Dict[str, str]], str]:
        """Query Tavily AI search API."""
        try:
            payload = {
                "api_key": self.tavily_api_key,
                "query": query,
                "search_depth": search_depth or self.tavily_search_depth,
                "max_results": max_results or self.max_results,
                "include_raw_content": False,
                "time_range": "year",
            }
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://api.tavily.com/search", json=payload)
                if resp.status_code != 200:
                    err_info = resp.text[:150]
                    return [], f"Tavily API HTTP {resp.status_code}: {err_info}"

                data = resp.json()
                results = []
                for item in data.get("results", []):
                    title = str(item.get("title") or "").strip()
                    snippet = str(item.get("content") or "").strip()
                    link = str(item.get("url") or "").strip()
                    published = str(item.get("published_date") or "").strip()[:20]
                    if title and snippet:
                        results.append({
                            "title": title,
                            "snippet": snippet,
                            "link": link,
                            "published": published,
                            "query": query,
                            "source_engine": "tavily",
                        })

                if not results:
                    return [], f"Zero search results returned by Tavily for '{query}'"
                return results, ""

        except Exception as e:
            return [], f"Tavily search failed for '{query}': {str(e)}"

    def _extract_tavily(self, urls: List[str]) -> Tuple[List[Dict[str, str]], str]:
        """Extract clean page content for URLs via Tavily /extract endpoint."""
        try:
            payload = {
                "api_key": self.tavily_api_key,
                "urls": urls,
                "extract_depth": "basic",
            }
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://api.tavily.com/extract", json=payload)
                if resp.status_code != 200:
                    return [], f"Tavily extract HTTP {resp.status_code}: {resp.text[:150]}"
                data = resp.json()
                pages = []
                for item in data.get("results", []):
                    content = str(item.get("raw_content") or item.get("content") or "").strip()
                    if content:
                        pages.append({
                            "url": str(item.get("url") or urls[0]).strip(),
                            "title": str(item.get("title") or "").strip(),
                            "published": "",
                            "content": content[:6000],
                        })
                if not pages:
                    return [], "Tavily extract returned empty content"
                return pages, ""
        except Exception as e:
            return [], f"Tavily extract failed: {str(e)}"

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
                                "published": "",
                                "query": query,
                                "source_engine": "duckduckgo",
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
                        "Recommendation: Add EXA_API_KEY or TAVILY_API_KEY in .env to bypass ISP filtering."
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
                "published": "",
                "query": query,
                "source_engine": "mock",
            }
        ]
