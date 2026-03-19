from __future__ import annotations

from dataclasses import dataclass

from deams.config import DEAMSConfig
from deams.models.adapters import ModelAdapter, build_adapters_from_config


@dataclass(slots=True)
class RuntimeBackend:
    mode: str
    supports_real_models: bool = False

    @classmethod
    def from_config(cls, config: DEAMSConfig) -> "RuntimeBackend":
        mode = "stubbed"
        if config.training.use_unsloth:
            mode = "stubbed-unsloth-ready"
        return cls(mode=mode, supports_real_models=False)

    def build_adapters(self, config: DEAMSConfig | None = None) -> list[ModelAdapter]:
        if config is None:
            raise ValueError("config is required to build adapters")
        return build_adapters_from_config(config)
