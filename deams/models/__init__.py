"""Model adapter interfaces for heterogeneous DEAMS agents.

This package exposes the *real* Transformers-backed adapters by default.
"""

from deams.models.adapters_real import (
    ModelAdapter,
    ModelAdapterOutput,
    build_adapters_from_config,
    build_default_adapters,
)

__all__ = ["ModelAdapter", "ModelAdapterOutput", "build_default_adapters", "build_adapters_from_config"]
