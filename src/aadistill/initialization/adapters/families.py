"""Hugging Face model types this package defines itself, and their explicit registration.

A checkpoint of one of these loads through ``AutoModelForCausalLM`` only after
its family's ``register_auto_classes`` ran -- something a caller DOES, never an
import side effect (the adapter bootstrap rule). A loader that reads arbitrary
checkpoints (a trainer resuming one, an evaluation, an engine check) calls
:func:`register_custom_model_families` first.
"""
from __future__ import annotations

import importlib

#: ``model_type`` -> the module whose ``register_auto_classes`` resolves it
CUSTOM_MODEL_FAMILIES = {
    "aad_projected_residual": "aadistill.initialization.adapters.projected_residual",
    "aad_recurrent_depth": "aadistill.initialization.adapters.recurrent_depth",
}

#: ``model_type`` -> the shipped architecture family whose adapter describes ONE parameter block of that custom family.
#: A recurrent-depth model's blocks are the base family's decoder layers, executed on a schedule
#: (``config.layer_to_block``), so whatever reads a block's modules through an adapter (the module-output term's
#: residual writes, `aadistill.training.module_output.resolve`) reads them through the base family's. A family whose
#: blocks are not another family's has no entry.
BLOCK_FAMILIES = {"aad_recurrent_depth": "qwen3"}

__all__ = ["CUSTOM_MODEL_FAMILIES", "BLOCK_FAMILIES", "register_custom_model_families", "block_family"]


def register_custom_model_families() -> tuple[str, ...]:
    """Register every custom model type with the Auto classes. Idempotent."""
    for module in CUSTOM_MODEL_FAMILIES.values():
        importlib.import_module(module).register_auto_classes()
    return tuple(CUSTOM_MODEL_FAMILIES)


def block_family(model_type: str | None) -> str | None:
    """The shipped family whose adapter describes one block of ``model_type`` (`BLOCK_FAMILIES`), else None."""
    return BLOCK_FAMILIES.get(model_type) if model_type is not None else None
