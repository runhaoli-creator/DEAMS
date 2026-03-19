from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class BeliefTuple(BaseModel):
    """Peer-to-peer message for epistemic alignment."""

    agent_id: str
    agent_role: Literal["perception", "reasoning", "verification"]
    semantic_class: str
    uncertainty: float = Field(ge=0.0)
    feature_vector: list[float]
    belief_distribution: dict[str, float]

    @field_validator("belief_distribution")
    @classmethod
    def validate_distribution(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("belief_distribution must not be empty")
        total = sum(value.values())
        if total <= 0:
            raise ValueError("belief_distribution must sum to a positive value")
        return {key: prob / total for key, prob in value.items()}


class ConsensusResult(BaseModel):
    """Output of one consensus update step for a recipient agent."""

    recipient_agent_id: str
    updated_distribution: dict[str, float]
    aggregate_confidence: float = Field(ge=0.0, le=1.0)
    contributing_peers: list[str]


class AgentSpec(BaseModel):
    agent_id: str
    model_name: str
    role: Literal["perception", "reasoning"]
    gpu_id: int = Field(ge=0)


class SwarmSpec(BaseModel):
    name: str
    agents: list[AgentSpec]
    transport: Literal["nvlink", "tcp", "infiniband"] = "nvlink"


class MetricRecord(BaseModel):
    success: bool
    tokens_used: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    correct: bool
