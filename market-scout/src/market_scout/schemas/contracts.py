"""Enterprise Pydantic schemas enforcing strict data validation between agents."""

from typing import Any, List, Optional
from pydantic import BaseModel, Field, model_validator


class CompetitorGapItem(BaseModel):
    competitor: str = Field(description="Name of the competitor")
    primary_usp: str = Field(description="Their core selling point or value proposition")
    pricing_friction: str = Field(description="Known pricing complaints, hidden tiers, or high cost barriers")
    critical_vulnerability: str = Field(description="Specific weakness or frequent user complaint")
    attack_angle: str = Field(description="How our product can exploit this weakness")


class PainPointOpportunityItem(BaseModel):
    pain_point: str = Field(description="Description of the customer problem or unmet need")
    severity: int = Field(ge=1, le=10, description="Pain level (1=mild, 10=dealbreaker)")
    frequency: int = Field(ge=1, le=10, description="How often this complaint appears (1=rare, 10=ubiquitous)")
    competitor_gap: int = Field(ge=1, le=10, description="How poorly competitors solve this (1=solved, 10=ignored)")
    total_score: float = Field(default=0.0, description="Calculated opportunity score: (severity * frequency * gap) / 10")
    classification: str = Field(default="Strategic Bet", description="Immediate Win (>60) | Strategic Bet (30-60) | Low Value (<30)")

    @model_validator(mode="after")
    def calculate_score(self) -> "PainPointOpportunityItem":
        """Auto-compute total_score when left at default 0.0."""
        if self.total_score == 0.0:
            self.total_score = round((self.severity * self.frequency * self.competitor_gap) / 10.0, 1)
        return self


class ICEActionItem(BaseModel):
    priority: str = Field(description="P1, P2, or P3")
    action_experiment: str = Field(description="Specific actionable marketing campaign or product experiment")
    impact: int = Field(ge=1, le=10, description="Potential revenue/growth impact (1-10)")
    confidence: int = Field(ge=1, le=10, description="Degree of certainty it will succeed (1-10)")
    ease: int = Field(ge=1, le=10, description="Speed and simplicity of implementation (1-10)")
    ice_total: int = Field(default=0, description="Impact * Confidence * Ease (1-1000)")
    recommended_channel: str = Field(description="Target channel (e.g., SEO, Reddit outreach, Cold Email, Meta Ads)")

    @model_validator(mode="after")
    def compute_ice(self) -> "ICEActionItem":
        """Auto-compute ice_total when left at default 0."""
        if self.ice_total == 0:
            self.ice_total = self.impact * self.confidence * self.ease
        return self


class AnalystMatricesSchema(BaseModel):
    competitor_matrix: List[CompetitorGapItem] = Field(default_factory=list)
    opportunity_matrix: List[PainPointOpportunityItem] = Field(default_factory=list)
    macro_trends: List[str] = Field(default_factory=list)
    uncontested_positioning: str = Field(default="")


class CriticEvaluationSchema(BaseModel):
    score: int = Field(ge=1, le=10, description="Rigorous research quality grade")
    approved: bool = Field(description="True if score >= 7 and no fabrications detected")
    critique: str = Field(description="Actionable feedback for revision or verification rationale")
    ice_priorities: List[ICEActionItem] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def derive_approved_if_missing(cls, data: Any) -> Any:
        """Derive approved from score >= 7 when omitted or None."""
        if isinstance(data, dict) and data.get("approved") is None and "score" in data:
            try:
                copied = dict(data)
                copied["approved"] = int(copied["score"]) >= 7
                return copied
            except (TypeError, ValueError):
                pass
        return data
