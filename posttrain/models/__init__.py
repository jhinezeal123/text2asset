"""Shared model loaders and compatibility patches for posttrain."""

from .youtu_vl import (
    DEFAULT_MODEL,
    TRANSFORMERS_SPEC,
    chunked_causal_lm_loss,
    collect_special_ids,
    compute_response_marker,
    ensure_pydensecrf_stub,
    find_lora_targets,
    is_youtu_vl,
    load_vlm,
    lora_target_regex,
    patch_youtu_vl_model,
    prepare_processor_inputs,
)

__all__ = [
    "DEFAULT_MODEL",
    "TRANSFORMERS_SPEC",
    "chunked_causal_lm_loss",
    "collect_special_ids",
    "compute_response_marker",
    "ensure_pydensecrf_stub",
    "find_lora_targets",
    "is_youtu_vl",
    "load_vlm",
    "lora_target_regex",
    "patch_youtu_vl_model",
    "prepare_processor_inputs",
]
