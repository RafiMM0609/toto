"""Client / Lead Scout agent supporting Exa, Tavily, and Serper Google Maps."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from ..config import LLMConfig, MarketConfig, SearchConfig
from ..llm.client import UniversalLLMClient
from ..tools.search import SearchTool
from .validator import _page_text

LEAD_DATA_START = "<!-- LEAD_DATA_START"
LEAD_DATA_END = "LEAD_DATA_END -->"

_WA_RE = re.compile(r"https?://(?:wa\.me|api\.whatsapp\.com/send)[^\s\"'<>)\]]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+62|62|08)[\d\s\-()]{8,16}|\+\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}")
_SOCIAL_RE = re.compile(
    r"https?://(?:www\.)?(?:instagram\.com|linkedin\.com/company)/[A-Za-z0-9._%-]+/?",
    re.IGNORECASE,
)
_BLOCKED_EMAIL_FRAGMENTS = (
    ".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif", "sentry", "example.com", "wixpress", "noreply", "no-reply",
)
_DIRECTORY_DOMAINS = (
    "wikipedia.org", "youtube.com", "facebook.com", "tiktok.com", "medium.com",
    "quora.com", "reddit.com", "tripadvisor.", "yelp.com", "tokopedia.com", "shopee.co.id",
)


def _norm_domain(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _safe_csv_cell(value: Any) -> str:
    text = str(value if value is not None else "").replace("\r", " ").replace("\n", " ").strip()
    if text and text[0] in ("=", "+", "-", "@", "\t"):
        return "'" + text
    return text


def normalize_whatsapp_link(raw_wa: str = "", phone: str = "") -> str:
    """Return a clean public wa.me link from an extracted WA URL or Indonesian/international mobile number."""
    wa = (raw_wa or "").strip().rstrip(".,;)")
    if wa.startswith(("http://", "https://")):
        return wa
    digits = re.sub(r"\D+", "", phone or "")
    if not digits:
        return ""
    if digits.startswith("08") and 10 <= len(digits) <= 14:
        return f"https://wa.me/62{digits[1:]}"
    if digits.startswith("628") and 10 <= len(digits) <= 15:
        return f"https://wa.me/{digits}"
    return ""


def extract_contacts_from_text(text: str) -> Dict[str, str]:
    """Extract public WhatsApp, email, phone, and social profile URLs from page text."""
    body = text or ""
    wa_match = _WA_RE.search(body)
    whatsapp = wa_match.group(0).rstrip(".,;)") if wa_match else ""

    email = ""
    for m in _EMAIL_RE.finditer(body):
        cand = m.group(0).strip()
        low = cand.lower()
        if not any(bad in low for bad in _BLOCKED_EMAIL_FRAGMENTS):
            email = cand
            break

    phone = ""
    phone_match = _PHONE_RE.search(body)
    if phone_match:
        cand_phone = re.sub(r"\s+", " ", phone_match.group(0)).strip()
        if len(re.sub(r"\D+", "", cand_phone)) >= 9:
            phone = cand_phone

    social_match = _SOCIAL_RE.search(body)
    social = social_match.group(0).rstrip(".,;)") if social_match else ""

    if not whatsapp and phone:
        whatsapp = normalize_whatsapp_link("", phone)

    return {
        "whatsapp": whatsapp,
        "email": email,
        "phone": phone,
        "social": social,
    }


def extract_lead_payload(markdown_text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Extract embedded JSON lead payload from a saved client-scout markdown report."""
    start_idx = markdown_text.find(LEAD_DATA_START)
    end_idx = markdown_text.find(LEAD_DATA_END)
    if start_idx < 0 or end_idx < 0 or end_idx <= start_idx:
        return None, markdown_text
    raw_json = markdown_text[start_idx + len(LEAD_DATA_START) : end_idx].strip()
    clean_md = (markdown_text[:start_idx].rstrip() + "\n" + markdown_text[end_idx + len(LEAD_DATA_END) :].lstrip()).strip() + "\n"
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict) and isinstance(parsed.get("leads"), list):
            return parsed, clean_md
    except Exception:
        pass
    return None, markdown_text


def leads_to_csv(leads: List[Dict[str, Any]]) -> str:
    """Serialize verified leads list into an Excel/Sheets-safe CSV string."""
    buf = io.StringIO()
    fieldnames = [
        "company",
        "fit_score",
        "verified",
        "category",
        "location",
        "rating",
        "website",
        "whatsapp",
        "phone",
        "email",
        "social",
        "buying_signal",
        "evidence_url",
        "fit_reason",
        "outreach_whatsapp",
        "outreach_email",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for lead in leads:
        writer.writerow({k: _safe_csv_cell(lead.get(k, "")) for k in fieldnames})
    return buf.getvalue()


class LeadScoutAgent:
    """Finds, verifies, qualifies, and drafts personalized outreach for prospective clients."""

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
        self.llm_client = llm_client
        self.search_tool = SearchTool(
            engine=search_cfg.get_effective_engine(),
            max_results=max(6, search_cfg.max_results_per_query),
            min_delay=search_cfg.min_delay_seconds,
            max_delay=search_cfg.max_delay_seconds,
            tavily_api_key=search_cfg.get_tavily_api_key(),
            exa_api_key=search_cfg.get_exa_api_key(),
            serper_api_key=search_cfg.get_serper_api_key(),
            exa_search_type=search_cfg.exa_search_type,
            tavily_search_depth=search_cfg.tavily_search_depth,
        )

    def discover_candidates(
        self,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Discover prospective client companies from Serper Google Maps (local) + Exa/Tavily web search."""
        icp = (self.market_cfg.niche or "").strip()
        geo = (self.market_cfg.geography or "Global").strip()
        offer = (self.market_cfg.offer or "").strip()
        target_count = max(3, min(int(self.market_cfg.target_count or 10), 25))

        candidates: List[Dict[str, Any]] = []
        seen_keys: set[str] = set()
        engines_used: List[str] = []
        queries_attempted = 0
        queries_successful = 0

        def emit_call(kind: str, label: str, ok: bool, engine: str) -> None:
            if event_callback:
                event_callback({
                    "type": "tool_call",
                    "stage": "scout",
                    "message": f"{label} ({'ok' if ok else 'no results'} via {engine})",
                    "data": {"kind": kind, "engine": engine, "ok": ok},
                })

        # 1. Local business discovery via Serper Google Maps (if SERPER_API_KEY configured or mock)
        if self.search_tool.serper_api_key or self.search_tool.engine == "mock":
            queries_attempted += 1
            places, err, eng = self.search_tool.search_places(
                query=icp,
                location="" if geo.lower() == "global" else geo,
                max_results=min(20, target_count + 4),
            )
            ok = bool(places and not err)
            emit_call("maps", f"Google Maps: {icp} ({geo})", ok, eng)
            if ok:
                queries_successful += 1
                engines_used.append(eng)
                for p in places:
                    website = str(p.get("website") or "").strip()
                    name = str(p.get("name") or "").strip()
                    key = _norm_domain(website) or re.sub(r"\W+", "", name.lower())
                    if not key or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    phone = str(p.get("phone") or "").strip()
                    candidates.append({
                        "company": name,
                        "website": website,
                        "category": str(p.get("category") or "").strip(),
                        "location": str(p.get("address") or geo).strip(),
                        "rating": f"{p['rating']} ({p.get('rating_count') or 0} reviews)" if p.get("rating") else "",
                        "phone": phone,
                        "whatsapp": normalize_whatsapp_link("", phone),
                        "email": "",
                        "social": "",
                        "evidence_url": website or str(p.get("maps_url") or ""),
                        "snippet": (
                            f"Google Maps listing: {name} | Category: {p.get('category') or 'Business'} | "
                            f"Address: {p.get('address') or geo} | Rating: {p.get('rating') or 'N/A'}"
                        ),
                        "source_engine": eng,
                        "maps_verified": True,
                    })

        # 2. Web discovery via Exa / Tavily / Serper / DDG
        geo_suffix = "" if geo.lower() == "global" else f" {geo}"
        web_queries = [
            f"{icp}{geo_suffix} official website",
            f"{icp}{geo_suffix} contact whatsapp",
        ]
        if offer:
            web_queries.append(f"{icp}{geo_suffix} {offer[:50]}")

        for q in web_queries:
            queries_attempted += 1
            results, err, eng = self.search_tool.search(q, provider="auto", max_results=8)
            ok = bool(results and not err)
            emit_call("search", q, ok, eng)
            if ok:
                queries_successful += 1
                if eng not in engines_used:
                    engines_used.append(eng)
                for item in results:
                    link = str(item.get("link") or "").strip()
                    dom = _norm_domain(link)
                    if not dom or any(bad in dom for bad in _DIRECTORY_DOMAINS):
                        continue
                    if dom in seen_keys:
                        continue
                    seen_keys.add(dom)
                    title = str(item.get("title") or dom).strip()
                    company_guess = re.split(r"\s[-|–—:]\s", title)[0].strip()[:60] or dom
                    snippet = str(item.get("snippet") or "").strip()
                    extracted = extract_contacts_from_text(f"{title} {snippet} {link}")
                    candidates.append({
                        "company": company_guess,
                        "website": f"https://{dom}",
                        "category": "",
                        "location": geo,
                        "rating": "",
                        "phone": extracted["phone"],
                        "whatsapp": extracted["whatsapp"],
                        "email": extracted["email"],
                        "social": extracted["social"],
                        "evidence_url": link,
                        "snippet": snippet[:500],
                        "source_engine": eng,
                        "maps_verified": False,
                    })

        meta = {
            "engine_used": "+".join(dict.fromkeys(engines_used)) or self.search_tool.engine,
            "total_queries_attempted": queries_attempted,
            "successful_queries": queries_successful,
            "failed_queries": queries_attempted - queries_successful,
            "total_delay_seconds": 0.0,
            "is_live_data": queries_successful > 0,
            "candidates_found": len(candidates),
        }
        return candidates[: max(target_count + 4, 14)], meta

    def verify_and_enrich(
        self,
        candidates: List[Dict[str, Any]],
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """Verify candidate URLs & extract public contact details (WA, email, phone, social)."""
        enriched: List[Dict[str, Any]] = []
        verified_count = 0

        for cand in candidates:
            item = dict(cand)
            url = str(item.get("website") or item.get("evidence_url") or "").strip()
            page_text = ""

            if url.startswith(("http://", "https://")) and self.search_tool.engine != "mock":
                if self.search_tool.exa_api_key or self.search_tool.tavily_api_key:
                    page_dict, err, _ = self.search_tool.extract_page(url)
                    if page_dict and not err:
                        page_text = str(page_dict.get("content") or "")
                if not page_text:
                    fetched = _page_text(url)
                    if fetched:
                        page_text = fetched[:5000]

            if page_text:
                contacts = extract_contacts_from_text(page_text)
                for field in ("whatsapp", "email", "phone", "social"):
                    if not item.get(field) and contacts.get(field):
                        item[field] = contacts[field]
                item["page_excerpt"] = page_text[:700]
                item["verified"] = True
            else:
                item["page_excerpt"] = str(item.get("snippet") or "")[:400]
                item["verified"] = bool(item.get("maps_verified"))

            if item["verified"]:
                verified_count += 1
            enriched.append(item)

            if event_callback and url:
                event_callback({
                    "type": "tool_call",
                    "stage": "validator",
                    "message": f"Checked {item['company']} ({'verified' if item['verified'] else 'unverified'})",
                    "data": {"kind": "fetch", "verified": item["verified"]},
                })

        return enriched, len(enriched), verified_count

    def qualify_and_draft_outreach(
        self,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Score each verified candidate (1-10) and write personalized WA & Email outreach."""
        if not candidates:
            return []

        target_count = max(3, min(int(self.market_cfg.target_count or 10), 25))
        offer = (self.market_cfg.offer or "digital growth & automation services").strip()
        icp = (self.market_cfg.niche or "").strip()
        geo = (self.market_cfg.geography or "Global").strip()

        dossier_rows = []
        for idx, c in enumerate(candidates):
            dossier_rows.append({
                "idx": idx,
                "company": c.get("company", ""),
                "website": c.get("website", ""),
                "category": c.get("category", ""),
                "location": c.get("location", ""),
                "rating": c.get("rating", ""),
                "phone": c.get("phone", ""),
                "whatsapp": c.get("whatsapp", ""),
                "email": c.get("email", ""),
                "social": c.get("social", ""),
                "evidence_url": c.get("evidence_url", ""),
                "verified": bool(c.get("verified")),
                "excerpt": str(c.get("page_excerpt") or c.get("snippet") or "")[:360],
            })

        system_prompt = (
            "You are a B2B Sales & Client Acquisition Analyst. "
            "Given grounded candidate companies from live Google Maps / web search, qualify them for the user's offer. "
            "STRICT RULES:\n"
            "1. ONLY output candidates from the provided list using their exact 'idx'. Never invent companies, URLs, phones, or emails.\n"
            "2. Score each candidate fit_score from 1 to 10 based on ICP match, contactability, and visible buying signal.\n"
            "3. Write concise, non-spammy, personalized outreach_whatsapp (2-3 short lines, natural tone matching the market region language) "
            "and outreach_email (Subject + 3-4 short lines) referencing a real detail from their excerpt/listing.\n"
            "4. Return STRICT JSON ONLY as an array of objects with keys: "
            "idx, fit_score, buying_signal, fit_reason, outreach_whatsapp, outreach_email."
        )
        user_prompt = (
            f"Offer / Service: {offer}\n"
            f"Target ICP: {icp}\n"
            f"Location: {geo}\n"
            f"Max leads to return: {target_count}\n\n"
            f"GROUNDED CANDIDATES:\n{json.dumps(dossier_rows, ensure_ascii=False)}"
        )

        model = self.llm_cfg.get_model_for_agent("analyst")
        raw = ""
        try:
            raw = self.llm_client.generate(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                temperature=0.3,
                max_tokens=3200,
            )
        except Exception:
            raw = ""

        parsed_items = self._parse_llm_leads_json(raw)
        by_idx = {int(row["idx"]): row for row in parsed_items if isinstance(row, dict) and str(row.get("idx", "")).isdigit()}

        qualified: List[Dict[str, Any]] = []
        for idx, c in enumerate(candidates):
            ai = by_idx.get(idx)
            if ai is None and parsed_items:
                continue
            fit_score = self._clamp_score(ai.get("fit_score") if ai else (8 if c.get("verified") else 6))
            company = str(c.get("company") or "Prospect").strip()
            buying_signal = str(
                (ai.get("buying_signal") if ai else "")
                or c.get("rating")
                or str(c.get("snippet") or "")[:140]
                or "Active public business presence matching ICP"
            ).strip()
            fit_reason = str(
                (ai.get("fit_reason") if ai else "")
                or f"Matches '{icp}' in {geo}"
            ).strip()
            default_wa = (
                f"Halo tim {company}, saya lihat profil bisnis {company} dan sepertinya {offer} bisa bantu optimalkan operasional/konversi tim Anda. "
                f"Boleh saya kirimkan 2-3 ide singkat yang relevan untuk {company}?"
            )
            default_email = (
                f"Subject: Ide singkat untuk {company}\n\n"
                f"Halo tim {company},\n\n"
                f"Saya melihat kehadiran online {company} ({c.get('website') or c.get('location')}). "
                f"Kami membantu bisnis di bidang {icp} dengan {offer}. Jika berkenan, saya bisa kirimkan audit singkat gratis 3 menit untuk {company}."
            )
            qualified.append({
                "company": company,
                "website": str(c.get("website") or ""),
                "category": str(c.get("category") or ""),
                "location": str(c.get("location") or geo),
                "rating": str(c.get("rating") or ""),
                "phone": str(c.get("phone") or ""),
                "whatsapp": str(c.get("whatsapp") or ""),
                "email": str(c.get("email") or ""),
                "social": str(c.get("social") or ""),
                "evidence_url": str(c.get("evidence_url") or c.get("website") or ""),
                "verified": bool(c.get("verified")),
                "fit_score": fit_score,
                "buying_signal": buying_signal,
                "fit_reason": fit_reason,
                "outreach_whatsapp": str((ai.get("outreach_whatsapp") if ai else "") or default_wa).strip(),
                "outreach_email": str((ai.get("outreach_email") if ai else "") or default_email).strip(),
            })

        qualified.sort(key=lambda r: (r["verified"], r["fit_score"], bool(r["whatsapp"] or r["phone"] or r["email"])), reverse=True)
        return qualified[:target_count]

    @staticmethod
    def _parse_llm_leads_json(raw: str) -> List[Dict[str, Any]]:
        if not raw:
            return []
        text = raw.strip()
        m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text)
        if m:
            text = m.group(1)
        else:
            start = text.find("[")
            end = text.rfind("]")
            if start >= 0 and end > start:
                text = text[start : end + 1]
        try:
            data = json.loads(text)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    @staticmethod
    def _clamp_score(val: Any) -> int:
        try:
            return max(1, min(10, int(round(float(val)))))
        except Exception:
            return 7

    def compile_report(
        self,
        leads: List[Dict[str, Any]],
        search_meta: Dict[str, Any],
        verified_count: int,
        total_count: int,
    ) -> Tuple[str, int]:
        """Compile a clean Markdown report + embedded JSON payload for interactive UI & CSV export."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        icp = self.market_cfg.niche
        offer = self.market_cfg.offer or "General B2B Services"
        geo = self.market_cfg.geography or "Global"
        contactable = sum(1 for lead in leads if lead.get("whatsapp") or lead.get("phone") or lead.get("email"))
        avg_fit = round(sum(lead.get("fit_score", 7) for lead in leads) / len(leads), 1) if leads else 0
        quality_score = max(1, min(10, int(round(avg_fit)) if leads else 4))

        provenance = "🟢 LIVE WEB & MAPS DATA VERIFIED" if search_meta.get("is_live_data") else "🟡 LIMITED LIVE COVERAGE"
        critique_note = (
            f"Discovered {len(leads)} qualified leads ({verified_count}/{total_count} verified sources, "
            f"{contactable} with direct public contact info) via {search_meta.get('engine_used', 'search')}."
        )

        lines: List[str] = [
            "# 🎯 CLIENT LEAD SCOUT REPORT",
            f"**Target Niche:** {icp}  ",
            f"**Offer / Service:** {offer}  ",
            f"**Target Platform:** {self.market_cfg.platform.upper()}  ",
            f"**Target Region:** {geo}  ",
            f"**Date Generated:** {now_str}  ",
            f"**Data Provenance:** {provenance}  ",
            f"**Research Quality & Audit Score:** {quality_score}/10 — *{critique_note}*",
            "",
            "---",
            "",
            "## ⚡ 1. Lead Scout Summary",
            f"- **Qualified Leads Found:** {len(leads)} prospects for **{offer}**",
            f"- **Verified Sources:** {verified_count}/{total_count} candidates confirmed live",
            f"- **Directly Contactable:** {contactable}/{len(leads)} have public WhatsApp, phone, or email",
            f"- **Average ICP Fit Score:** {avg_fit}/10",
            f"- **Discovery Engines:** `{search_meta.get('engine_used', 'auto')}`",
            "",
            "## 🎯 2. Verified Client Prospects",
            "",
            "| # | Company | Fit | Contact | Location | Buying Signal |",
            "|---|---|---|---|---|---|",
        ]

        for i, lead in enumerate(leads, 1):
            contacts = []
            if lead.get("whatsapp"):
                contacts.append(f"[WhatsApp]({lead['whatsapp']})")
            elif lead.get("phone"):
                contacts.append(lead["phone"])
            if lead.get("email"):
                contacts.append(lead["email"])
            if lead.get("website"):
                contacts.append(f"[Web]({lead['website']})")
            contact_str = " · ".join(contacts) or "—"
            signal = str(lead.get("buying_signal") or "").replace("|", "/").replace("\n", " ")[:120]
            loc = str(lead.get("location") or geo).replace("|", "/")[:48]
            comp = str(lead.get("company") or "").replace("|", "/")
            badge = "✓" if lead.get("verified") else "○"
            lines.append(f"| {i} | **{comp}** {badge} | {lead.get('fit_score', 7)}/10 | {contact_str} | {loc} | {signal} |")

        lines.extend([
            "",
            "## 💬 3. Personalized Outreach Playbook",
            "",
        ])
        for i, lead in enumerate(leads, 1):
            lines.append(f"### {i}. {lead['company']} (Fit {lead['fit_score']}/10)")
            lines.append(f"- **Why they fit:** {lead['fit_reason']}")
            if lead.get("evidence_url"):
                lines.append(f"- **Source:** {lead['evidence_url']}")
            lines.append(f"- **WhatsApp Draft:**\n> {lead['outreach_whatsapp']}")
            lines.append("")

        payload = {
            "report_type": "clients",
            "icp": icp,
            "offer": offer,
            "geography": geo,
            "generated_at": now_str,
            "leads": leads,
        }
        lines.append(LEAD_DATA_START)
        lines.append(json.dumps(payload, ensure_ascii=False))
        lines.append(LEAD_DATA_END)

        return "\n".join(lines) + "\n", quality_score
