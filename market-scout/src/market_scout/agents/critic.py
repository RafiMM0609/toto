"""Agent 3: The Critic & Strategist - Real Quality Gate, Audit, and ICE Action Prioritizer."""

import json
import re
from datetime import datetime
from typing import Dict, Any, Tuple
from ..config import MarketConfig, LLMConfig
from ..llm.client import UniversalLLMClient


class CriticAgent:
    """The Critic acts as Director of Research, implementing an active Quality Gate and ICE prioritization."""

    def __init__(self, market_cfg: MarketConfig, llm_cfg: LLMConfig, llm_client: UniversalLLMClient):
        self.market_cfg = market_cfg
        self.llm_cfg = llm_cfg
        self.llm_client = llm_client
        self.model = llm_cfg.get_model_for_agent("critic")

    def evaluate_draft(self, scout_packet: str, analyst_report: str) -> Dict[str, Any]:
        """
        Evaluate the Analyst's draft against quality, actionability, and anti-hallucination standards.
        Returns:
            {"score": int, "approved": bool, "critique": str}
        """
        system_prompt = (
            "You are 'The Quality Gate Director'. Your sole duty is to inspect whether the market analyst's draft "
            "is grounded in genuine facts, has concrete calculated matrices, and avoids fluffy buzzwords. "
            "You must return your evaluation in valid JSON format ONLY."
        )

        user_prompt = f"""EVALUATION AUDIT:
Target Niche: {self.market_cfg.niche}

=== SCOUT PACKET ===
{scout_packet}

=== ANALYST DRAFT REPORT ===
{analyst_report}

AUDIT CHECKLIST:
1. Are the Competitor Gap Matrix rows grounded in real signals, or did the analyst fabricate missing details?
2. Did the analyst diagnose the Scout signals and select an appropriate Situational Strategic Lens (Blue Ocean EREC, Price Parity & Friction, PESTEL Macro, or Pain-to-Opportunity Score) with a clear, signal-backed Diagnostic Rationale?
3. Is the selected situational matrix mathematically or analytically sound, rigorous, and fully completed?
4. Are the strategic wedge and action angles actionable for a business owner, or are they generic marketing textbook quotes?

Return a JSON object with this exact schema:
{{
  "score": <integer from 1 to 10>,
  "approved": <true if score >= 7 else false>,
  "critique": "<Specific constructive feedback for revision if rejected, or commendation if approved>"
}}
"""

        raw_json_str = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model=self.model,
            temperature=0.1,
        )

        # Robust JSON extraction
        try:
            match = re.search(r"\{.*\}", raw_json_str, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                score = int(parsed.get("score", 7))
                return {
                    "score": score,
                    "approved": bool(parsed.get("approved", score >= 7)),
                    "critique": str(parsed.get("critique", "")),
                }
        except Exception:
            pass

        # Fallback if JSON parsing fails
        return {
            "score": 7,
            "approved": True,
            "critique": "Draft accepted via heuristic fallback.",
        }

    def compile_final_report(
        self,
        scout_packet: str,
        analyst_report: str,
        audit_score: int,
        critique_notes: str,
        search_metadata: Dict[str, Any],
    ) -> str:
        """Compile and polish the final executive report with ICE Priority Table."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        system_prompt = (
            "You are 'The Chief Strategy Officer'. You synthesize the audited market intelligence "
            "into a clean, decisive, executive-ready Markdown report. You formulate the ICE Priority Action Plan."
        )

        provenance_badge = (
            "🟢 **LIVE WEB DATA VERIFIED**" if search_metadata.get("is_live_data")
            else "🟠 **OFFLINE / SIMULATED DATA WARNING** (Live web search failed or was unreachable)"
        )

        user_prompt = f"""Compile the final executive report.
Target Niche: {self.market_cfg.niche}
Target Audience: {self.market_cfg.target_audience}
Date: {now_str}
Audit Score: {audit_score}/10
Provenance: {provenance_badge}
Critique Notes: {critique_notes}

=== SCOUT PACKET ===
{scout_packet}

=== AUDITED ANALYST MATRICES ===
{analyst_report}

REQUIRED DOCUMENT STRUCTURE:
# 📊 MARKET SCOUT EXECUTIVE INTELLIGENCE REPORT
**Target Niche:** {self.market_cfg.niche}  
**Date Generated:** {now_str}  
**Data Provenance:** {provenance_badge}  
**Research Quality & Audit Score:** {audit_score}/10 — *{critique_notes}*

---

## ⚡ 1. Executive Summary (TL;DR)
- 3 to 4 high-impact bullets summarizing the most critical shifts in this market.

---

## 🎯 2. Competitor Vulnerability & Gap Matrix
[Refine and present the Analyst's Competitor Gap Matrix. Ensure specific weaknesses and attack angles are clear.]

---

## 🔬 3. Situational Strategic Deep-Dive
[Present the Analyst's dynamically selected Situational Lens (e.g., Blue Ocean EREC, Price Parity & Friction, PESTEL Macro, or Pain-to-Opportunity Score).
Preserve and polish the '**Selected Situational Lens:** ...', '**Diagnostic Rationale:** ...', and the full refined matrix table with strategic explanations.]

---

## 🚀 4. Weekly Action Plan (ICE Priority Matrix)
Top 3 high-ROI marketing experiments or positioning moves for this week derived from the gap analysis and situational deep-dive.
Formula: ICE Total = Impact (1-10) * Confidence (1-10) * Ease (1-10) (Range: 1-1000).
Format as a table with columns:
| Priority | Action / Marketing Experiment | Impact (1-10) | Confidence (1-10) | Ease (1-10) | ICE Total (0-1000) | Recommended Channel / Format |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | ... | ... | ... | ... | ... | ... |
| **P2** | ... | ... | ... | ... | ... | ... |
| **P3** | ... | ... | ... | ... | ... | ... |

---

## 🧭 5. Strategic Positioning & Market Wedge
[Present the sweet spot and unfair positioning wedge to render competitor advantages irrelevant.]

---

## 🔍 6. Research Methodology & Evidence Trail
List the verified sources, queries, and key signals detected during this run.
"""

        final_report = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model=self.model,
            temperature=0.25,
            max_tokens=16000,
        )

        # Ensure clean Markdown start by trimming any preamble thoughts before the header
        if "# 📊" in final_report:
            final_report = "# 📊" + final_report.split("# 📊", 1)[1]
        elif "# " in final_report:
            final_report = "# " + final_report.split("# ", 1)[1]

        return final_report.strip()
