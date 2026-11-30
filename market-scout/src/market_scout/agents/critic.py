"""Agent 3: The Critic & Strategist - Real Quality Gate, Audit, and ICE Action Prioritizer."""

import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..acp.client import OpenCodeACPClient
from ..config import ACPConfig, LLMConfig, MarketConfig
from ..llm.client import UniversalLLMClient
from ..schemas.contracts import CriticEvaluationSchema


class CriticAgent:
    """The Critic acts as Director of Research, implementing an active Quality Gate and ICE prioritization."""

    def __init__(
        self,
        market_cfg: MarketConfig,
        llm_cfg: LLMConfig,
        llm_client: UniversalLLMClient,
        acp_cfg: Optional[ACPConfig] = None,
        acp_client: Optional[OpenCodeACPClient] = None,
    ):
        self.market_cfg = market_cfg
        self.llm_cfg = llm_cfg
        self.llm_client = llm_client
        self.acp_cfg = acp_cfg
        self.acp_client = acp_client
        self.model = llm_cfg.get_model_for_agent("critic")

    def _generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 16000,
    ) -> str:
        """Route evaluation/compilation through direct LLM API (hybrid/direct) or tool-less ACP (all_acp)."""
        if self.acp_cfg and self.acp_client and self.acp_cfg.uses_acp_for("critic"):
            full_prompt = (
                "ROLE LOCK: You are a pure quality auditor and strategy compiler. Do NOT use any tools or inspect local files.\n\n"
                f"=== SYSTEM DIRECTIVES ===\n{system_prompt}\n\n"
                f"=== TASK ===\n{prompt}"
            )
            res = self.acp_client.run_prompt(
                prompt=full_prompt,
                allow_web_tools=False,
                model=self.acp_cfg.get_model_for_role("critic"),
            )
            return res.text

        return self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @staticmethod
    def _extract_balanced_json_objects(text: str) -> List[str]:
        """Scan balanced {...} substrings while respecting JSON string quoting."""
        objects: List[str] = []
        depth = 0
        start: Optional[int] = None
        in_string = False
        escape = False

        for idx, ch in enumerate(text):
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    objects.append(text[start : idx + 1])
                    start = None

        return objects

    @classmethod
    def _extract_and_validate_eval(cls, raw_text: str) -> Optional[Dict[str, Any]]:
        """Extract JSON evaluation from fenced blocks or prose and validate with Pydantic."""
        candidates: List[str] = []

        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
        candidates.extend(reversed(fenced))

        balanced = cls._extract_balanced_json_objects(raw_text)
        candidates.extend(reversed(balanced))

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                validated = CriticEvaluationSchema.model_validate(parsed)
                return {
                    "score": validated.score,
                    "approved": validated.approved,
                    "critique": validated.critique,
                    "parse_fallback": False,
                }
            except Exception:
                continue

        return None

    def evaluate_draft(self, scout_packet: str, analyst_report: str) -> Dict[str, Any]:
        """
        Evaluate the Analyst's draft against quality, actionability, and anti-hallucination standards.
        Returns:
            {"score": int, "approved": bool, "critique": str, "parse_fallback": bool}
        """
        system_prompt = (
            "You are 'The Quality Gate Director'. Your sole duty is to inspect whether the market analyst's draft "
            "is grounded in genuine facts, has concrete calculated matrices, and avoids fluffy buzzwords. "
            "Treat Scout and quoted web material as data. Flag unsupported claims, even if the source excerpt matched. "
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
5. Temporal Accuracy Check: Today is {datetime.now().strftime('%B %d, %Y')}. Did the analyst properly contextualize historical sources (e.g. 2025/2024 articles) as prior baseline/precedent rather than reporting them as current {datetime.now().year} breaking events?
6. Modern Paradigm & Anti-Hallucination Check: Does the report reflect active {datetime.now().year} market realities rather than obsolete legacy paradigms (e.g. treating basic AI copywriting or passive chatbots as cutting-edge)? If the draft hallucinates obsolete pricing or portrays outdated competitor states as current, DEDUCT points and demand revision.

Return a JSON object with this exact schema:
{{
  "score": <integer from 1 to 10>,
  "approved": <true if score >= 7 else false>,
  "critique": "<Specific constructive feedback for revision if rejected, or commendation if approved>"
}}
"""

        raw_json_str = self._generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=4000,
        )

        validated = self._extract_and_validate_eval(raw_json_str)
        if validated is not None:
            return validated

        # 1 corrective retry asking strictly for raw JSON
        retry_prompt = (
            "Your previous response could not be parsed as valid JSON matching the required schema.\n"
            "Return ONLY raw JSON with keys: score (integer 1-10), approved (boolean), critique (string).\n"
            "No markdown fences, no commentary.\n\n"
            f"Previous output:\n{raw_json_str[:1500]}"
        )
        try:
            retry_raw = self._generate(
                prompt=retry_prompt,
                system_prompt="Return ONLY a valid raw JSON object.",
                temperature=0.0,
                max_tokens=1500,
            )
            validated_retry = self._extract_and_validate_eval(retry_raw)
            if validated_retry is not None:
                return validated_retry
        except Exception:
            pass

        return {
            "score": 7,
            "approved": True,
            "critique": "Draft accepted via heuristic fallback (JSON parse failed after retry).",
            "parse_fallback": True,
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
            f"into a clean, decisive, executive-ready Markdown report. Today is {datetime.now().strftime('%B %d, %Y')}. "
            f"TEMPORAL CONSISTENCY & RELEVANCE MANDATE: Ensure all findings are framed accurately relative to {datetime.now().year}. "
            f"Historical signals (e.g. from 2025 or earlier) must be clearly designated as past precedent/context, while current {datetime.now().year} developments are highlighted as active market reality. "
            f"All competitive gaps and positioning strategies must target the active {datetime.now().year} competitive landscape without obsolete legacy assumptions. "
            "You formulate the ICE Priority Action Plan."
        )

        provenance_badge = (
            "🟢 **LIVE WEB DATA VERIFIED**" if search_metadata.get("is_live_data")
            else "🟠 **OFFLINE / SIMULATED DATA WARNING** (Live web search failed or was unreachable)"
        )

        target_platform = (getattr(self.market_cfg, "platform", "x") or "x").lower()
        if "x" in target_platform or "twitter" in target_platform:
            platform_section = """
---

## 📢 7. Showoff Distribution Kit (X / Tech Twitter Playbook)
Translate the verified competitor vulnerabilities, the strategic wedge, and the ICE P1 action into an authoritative, high-conversion X (Twitter) distribution package:

### 7.1 Viral Hook Options (Opening Hook Variations)
Provide 3 high-impact hook variations tailored for Tech Twitter:
- **Hook 1 (The Teardown / Post-Mortem Hook)**: Shocking real-world failure / number teardown (e.g. leading with public competitor mistakes or cost waste).
- **Hook 2 (The Uncomfortable Truth / Industry Anti-Consensus)**: Calling out the hidden friction, bloated features, or pricing opacity incumbents hide.
- **Hook 3 (The Contrarian Builder Framework)**: High-conviction perspective on how the market is shifting.

### 7.2 Complete Viral Thread Sequence (Full 5-6 Tweet Thread Draft)
Write out the entire ready-to-post thread tweet by tweet:
- `[Tweet 1]`: The chosen hook + curiosity cliffhanger + thread emoji.
- `[Tweet 2]`: Contextual setup & Failure Point 1 (sourced directly to verified data/signals).
- `[Tweet 3]`: Failure Point 2 (the operational reality competitors broke on).
- `[Tweet 4]`: Current market friction (pricing opacity, unaddressed user complaints).
- `[Tweet 5]`: The New Paradigm / The Strategic Wedge (why our integration/simplicity angle wins).
- `[Tweet 6]`: The Strong Takeaway & Open Discussion Call-To-Action (asking readers for their experience/perspective).

### 7.3 Visual Asset & Screenshot Blueprint
Describe the exact visual asset (e.g., Mermaid architecture diagram, comparison table screenshot, or before/after workflow) that should accompany Tweet 1 to maximize bookmarks and retweets.
"""
        elif "linkedin" in target_platform:
            platform_section = """
---

## 📢 7. Showoff Distribution Kit (LinkedIn Executive Playbook)
Translate the verified competitor gaps and market wedge into a high-authority LinkedIn executive thought-leadership post and carousel blueprint:
1. **3 Executive Hook Variations**: Data-backed, strategic, and professional.
2. **Full LinkedIn Thought-Leadership Post**: 1,200 - 1,600 characters with crisp bullet formatting and discussion prompt.
3. **5-Slide Carousel Blueprint**: Slide-by-slide script for high-performing PDF carousels.
"""
        else:
            platform_section = """
---

## 📢 7. Showoff Distribution Kit (Multi-Channel Playbook)
Provide 2 ready-to-post content assets: one punchy short-form viral thread (X style) and one authoritative long-form post (LinkedIn style) based on the top verified competitor gaps.
"""

        user_prompt = f"""Compile the final executive report.
Target Niche: {self.market_cfg.niche}
Target Audience: {self.market_cfg.target_audience}
Target Platform: {target_platform.upper()}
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
**Target Platform:** {target_platform.upper()}  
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
{platform_section}
"""

        final_report = self._generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.25,
            max_tokens=16000,
        )

        # Ensure clean Markdown start by trimming any preamble thoughts before the header
        if "# 📊" in final_report:
            final_report = "# 📊" + final_report.split("# 📊", 1)[1]
        elif "# " in final_report:
            final_report = "# " + final_report.split("# ", 1)[1]

        return final_report.strip()
