"""Enterprise Pydantic schemas enforcing strict data validation between agents."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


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

    @field_validator("total_score", mode="before")
    def calculate_score(cls, v, values):
        # Auto-compute if missing
        if isinstance(values, dict):
            sev = values.get("severity", 5)
            freq = values.get("frequency", 5)
            gap = values.get("competitor_gap", 5)
            computed = (sev * freq * gap) / 10.0
            return round(computed, 1)
        return v


class ICEActionItem(BaseModel):
    priority: str = Field(description="P1, P2, or P3")
    action_experiment: str = Field(description="Specific actionable marketing campaign or product experiment")
    impact: int = Field(ge=1, le=10, description="Potential revenue/growth impact (1-10)")
    confidence: int = Field(ge=1, le=10, description="Degree of certainty it will succeed (1-10)")
    ease: int = Field(ge=1, le=10, description="Speed and simplicity of implementation (1-10)")
    ice_total: int = Field(default=0, description="Impact * Confidence * Ease (1-1000)")
    recommended_channel: str = Field(description="Target channel (e.g., SEO, Reddit outreach, Cold Email, Meta Ads)")

    @field_validator("ice_total", mode="before")
    def compute_ice(cls, v, values):
        if isinstance(values, dict):
            i = values.get("impact", 5)
            c = values.get("confidence", 5)
            e = values.get("ease", 5)
            return i * c * e
        return v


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
