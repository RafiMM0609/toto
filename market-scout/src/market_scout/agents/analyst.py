"""Agent 2: The Analyst - Framework Synthesis & Business Matrices Calculation."""

from typing import Optional
from ..config import MarketConfig, LLMConfig
from ..llm.client import UniversalLLMClient


class AnalystAgent:
    """The Analyst applies rigorous consulting frameworks and calculated matrices."""

    def __init__(self, market_cfg: MarketConfig, llm_cfg: LLMConfig, llm_client: UniversalLLMClient):
        self.market_cfg = market_cfg
        self.llm_cfg = llm_cfg
        self.llm_client = llm_client
        self.model = llm_cfg.get_model_for_agent("analyst")

    def run(self, scout_packet: str, critique_feedback: Optional[str] = None) -> str:
        """
        Process Scout intelligence and produce structured analytical matrices.
        Supports iterative refinement if the Critic provided revision feedback.
        """
        system_prompt = (
            "You are 'The Senior Market Strategist', trained at top-tier strategy firms (McKinsey/Bain). "
            "You convert unstructured market signals into rigorous, mathematical matrices and strategic positioning frameworks. "
            "ANTI-HALLUCINATION RULE: Every claim, competitor name, and friction point MUST be grounded in the provided Scout data. "
            "If data is missing for a specific competitor, clearly annotate 'Insufficient live data' rather than fabricating details."
        )

        refinement_clause = ""
        if critique_feedback:
            refinement_clause = f"""
=== ⚠️ PREVIOUS CRITIC REVIEW & REVISION REQUEST ===
The Quality Director reviewed your previous draft and noted these issues:
{critique_feedback}
You MUST address these criticisms and improve accuracy/depth in this revision!
===================================================
"""

        user_prompt = f"""Target Market Profile:
- Niche: {self.market_cfg.niche}
- Target Audience: {self.market_cfg.target_audience}
- Competitors: {', '.join(self.market_cfg.competitors)}
- Geography: {self.market_cfg.geography}
{refinement_clause}

=== SCOUT INTELLIGENCE PACKET ===
{scout_packet}
=== END SCOUT PACKET ===

YOUR MANDATE:
Synthesize this intelligence into a deep analytical report featuring the following THREE required matrices:

---
### 1. Competitor Gap Matrix (Tabel Analisis Celah Kompetitor)
Markdown table with columns:
| Competitor | Primary USP | Pricing Model & Friction | Critical Vulnerability (Customer Complaints) | Our Exploitable Attack Angle |
Fill this out for each competitor. If data was insufficient in the Scout packet, explicitly state 'Data not captured'.

---
### 2. Pain-to-Opportunity Scoring Matrix (Matriks Peluang Terhitung)
Identify the top 4-5 customer pain points and calculate their Opportunity Score using the formula:
$$\\text{{Opportunity Score}} = \\frac{{\\text{{Severity (1-10)}} \\times \\text{{Frequency (1-10)}} \\times \\text{{Competitor Inability to Solve (1-10)}}}}{{10}}$$
Provide a Markdown table with columns:
| Customer Pain Point | Severity (1-10) | Frequency (1-10) | Competitor Gap (1-10) | Total Score (0-100) | Classification (Immediate Win / Strategic Bet / Low Value) |

---
### 3. PESTEL & Macro Environment Shifts
Top 3 macro trends (Technological, Economic, or Social) supported by current market signals.

---
### 4. Uncontested Market Positioning (Blue Ocean Strategy)
Describe the specific sweet spot our brand should occupy to render competitor advantages irrelevant.
"""

        analysis_output = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model=self.model,
            temperature=0.3,
        )
        return analysis_output
