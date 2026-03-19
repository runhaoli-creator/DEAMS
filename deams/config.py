from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    model_name: str
    count: int = Field(ge=1)
    role: str
    quantization: str
    backend: str = "stub"


class UQConfig(BaseModel):
    num_samples: int = Field(default=5, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    semantic_judge_model: str


class TrainingConfig(BaseModel):
    algorithm: str
    learning_rate: float = Field(gt=0.0)
    lora_rank: int = Field(ge=1)
    group_size: int = Field(ge=1)
    deepspeed_stage: str
    use_unsloth: bool = True
    zero3_config: str = "configs/deepspeed/zero3_nvfp4.json"
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    backend_mode: str = "stubbed"
    max_steps: int = Field(default=100, ge=1)


class InfrastructureConfig(BaseModel):
    gpus: int = Field(ge=1)
    interconnect: str
    precision: str
    gpu_type: str = "NVIDIA Blackwell 6000"
    gpu_memory_gb: int = Field(default=96, ge=1)


class BeliefExchangeConfig(BaseModel):
    transport: str = "nvlink"
    tuple_fields: list[str]
    consensus_rule: str


class EvaluationConfig(BaseModel):
    datasets: list[str]
    baselines: list[str]
    metrics: list[str]


class DEAMSConfig(BaseModel):
    experiment_name: str
    swarm_name: str
    objective: str
    models: list[ModelConfig]
    uncertainty_quantification: UQConfig
    belief_exchange: BeliefExchangeConfig
    training: TrainingConfig
    infrastructure: InfrastructureConfig
    evaluation: EvaluationConfig


def load_config(path: str | Path) -> DEAMSConfig:
    with open(path, "r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle)
    return DEAMSConfig.model_validate(data)
