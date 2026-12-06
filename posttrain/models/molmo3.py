"""Loader and training patches for allenai/Molmo3-4B.

Fixes inference-only assumptions in upstream `modeling_molmo3.py` and `processing_molmo3.py`:
1. `Molmo3ForConditionalGeneration.forward()` ignores `labels` (`loss=None`), defaults `use_cache=True`,
   and materializes full `[B, L, 152064]` logits -> computes `ln_f` + chunked CE loss over valid
   tokens, honors `logits_to_keep`, and optionally omits `logits` during SFT (`labels is not None`).
2. `Molmo3PreTrainedModel.supports_gradient_checkpointing = False` and `Molmo3TextModel` loops over
   `self.blocks` without checkpointing -> enables GC cleanly across `blocks` (with optional skip).
3. `Molmo3Model.encode_images()` always runs `mask_affinity` and `subpatch_conv` -> skips grounding
   vision heads when `grounding_state is None` and prompt has no grounding tokens, and wraps frozen
   `vit` forward in `torch.no_grad()`.
4. `Molmo3Processor` forbids `"role": "system"`, omits trailing `<|im_end|>` on assistant turns when
   `add_generation_prompt=False`, rejects `padding=` / `max_image_patches=` kwargs, expects flat
   `images` lists, and omits `"auto_map"` on `save_pretrained()` -> handled via helpers below.
5. `Molmo3Model.__init__` rejects `flash_attention*` -> forces `"sdpa"` (or `"flex_attention"`/`"eager"`).
"""

from __future__ import annotations

import functools
import importlib.util
import inspect
import json
import os
import shutil
import sys
import types
from typing import Any

DEFAULT_MODEL = "allenai/Molmo3-4B"
TRANSFORMERS_SPEC = "transformers>=5.2"
PEFT_SPEC = "peft>=0.18.0"
DEFAULT_IMG_SIZE = 378
DEFAULT_MAX_CROPS = 1

_DTYPE_ALIASES = {
    "bf16": "bfloat16",
    "fp16": "float16",
    "fp32": "float32",
}

_MOLMO3_VISION_TOKENS = (
    "<im_start>",
    "<im_end>",
    "<im_patch>",
    "<im_col>",
    "<low_res_im_start>",
    "<im_low>",
    "<frame_start>",
    "<frame_end>",
    "<|image|>",
    "<|video|>",
)

_MOLMO3_GROUNDING_TOKENS = (
    "<|POINT_PATCH|>",
    "<|POINT_SUBPATCH|>",
    "<|POINT_LOC|>",
    "<|SEG_MASK|>",
    "<|CENTER_PATCH|>",
    "<|CORRESPONDING_PATCH|>",
)

TURN_END_TOKEN = "<|im_end|>"

# Tensor kwargs HF `generate()` may pass that the inner `Molmo3Model.forward` is allowed not to accept.
_IGNORABLE_TENSOR_KWARGS = frozenset({"cache_position"})

_VISION_EXCLUDE_PARTS = (
    "vit",
    "visual",
    "vision_tower",
    "vision_model",
    "audio_tower",
    "siglip2",
    "lm_head",
    "wte",
    "embed_tokens",
    "mtp",
    "patch_k",
    "patch_q",
    "subpatch_q",
    "loc_q",
    "mask_q",
    "subpatch_hidden",
    "subpatch_loc_k",
    "subpatch_conv",
    "mask_affinity",
    "build_subpatch_embeddings",
    "build_location_embeddings",
    "subpatch_pos_embed",
)

_PROJECTOR_PARTS = (
    "connector",
    "multi_modal_projector",
    "projector",
    "merger",
)


def is_molmo3(model_or_name: Any) -> bool:
    """Return True if `model_or_name` is a Molmo3 model path/name, config, processor, or model object."""
    if isinstance(model_or_name, str):
        low = model_or_name.lower()
        return "molmo3" in low or "molmo-3" in low
    cls_name = type(model_or_name).__name__
    if cls_name.startswith("Molmo3"):
        return True
    cfg = getattr(model_or_name, "config", model_or_name)
    if getattr(cfg, "model_type", "") == "molmo3":
        return True
    name = getattr(cfg, "_name_or_path", "") or getattr(model_or_name, "name_or_path", "")
    low = str(name).lower()
    return "molmo3" in low or "molmo-3" in low


def _is_molmo3_processor(processor: Any) -> bool:
    if processor is None:
        return False
    cls_name = type(processor).__name__
    if cls_name == "Molmo3Processor" or "Molmo3" in cls_name:
        return True
    return hasattr(processor, "max_crops") and getattr(processor, "image_processor", None) is None


def _token_id(tok, text: str) -> int | None:
    try:
        tid = tok.convert_tokens_to_ids(text)
    except Exception:
        return None
    if not isinstance(tid, int) or tid < 0 or tid == getattr(tok, "unk_token_id", None):
        return None
    return tid


def turn_end_token(tok) -> str:
    """Token that closes an assistant turn: `<|im_end|>` when the vocab has it, else `eos_token`."""
    if _token_id(tok, TURN_END_TOKEN) is not None:
        return TURN_END_TOKEN
    return getattr(tok, "eos_token", None) or TURN_END_TOKEN


def stop_token_ids(tok) -> list[int]:
    """Token ids that end generation and must stay supervised in SFT labels (`<|im_end|>` + `eos_token_id`).

    The pad id may coincide with one of these (Qwen tokenizers often use `<|endoftext|>` for both pad and eos),
    so padding must be masked via `attention_mask`, never by token id.
    """
    ids: list[int] = []
    for tid in (_token_id(tok, TURN_END_TOKEN), getattr(tok, "eos_token_id", None)):
        if isinstance(tid, int) and tid not in ids:
            ids.append(tid)
    return ids


def _content_to_items(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [dict(item) if isinstance(item, dict) else {"type": "text", "text": str(item)} for item in content]
    return [{"type": "text", "text": str(content)}]


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(it.get("text", "")) for it in content if isinstance(it, dict) and it.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return str(content)


def normalize_messages_for_molmo3(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold any `role='system'` messages into the first `user` message, keeping media items first."""
    sys_chunks: list[str] = []
    out: list[dict[str, Any]] = []
    for m in msgs:
        role = m.get("role")
        if role == "system":
            txt = _extract_text(m.get("content", "")).strip()
            if txt:
                sys_chunks.append(txt)
        else:
            msg_copy = dict(m)
            if isinstance(m.get("content"), list):
                msg_copy["content"] = [dict(c) if isinstance(c, dict) else c for c in m["content"]]
            out.append(msg_copy)

    if not sys_chunks or not out:
        return out

    sys_text = "\n\n".join(sys_chunks)
    for m in out:
        if m.get("role") == "user":
            items = _content_to_items(m.get("content", ""))
            media = [c for c in items if c.get("type") in ("image", "image_url", "video", "video_url")]
            others = [c for c in items if c.get("type") not in ("image", "image_url", "video", "video_url")]
            merged_text = False
            new_others: list[dict[str, Any]] = []
            for c in others:
                if not merged_text and c.get("type") == "text":
                    cur_t = str(c.get("text", ""))
                    c_new = dict(c)
                    c_new["text"] = f"{sys_text}\n\n{cur_t}" if cur_t else sys_text
                    new_others.append(c_new)
                    merged_text = True
                else:
                    new_others.append(c)
            if not merged_text:
                new_others.insert(0, {"type": "text", "text": sys_text})
            if isinstance(m.get("content"), str) and not media and len(new_others) == 1:
                m["content"] = new_others[0]["text"]
            else:
                m["content"] = media + new_others
            break
    return out


def chunked_causal_lm_loss(
    hidden_states,
    labels,
    lm_head,
    chunk_size: int = 512,
    liger_flce=None,
    num_items_in_batch=None,
):
    """Compute shifted causal-LM cross-entropy only on `labels != -100` in small token chunks."""
    import torch
    import torch.nn.functional as F

    shift_hidden = hidden_states[..., :-1, :]
    shift_labels = labels[..., 1:]
    flat_labels = shift_labels.reshape(-1)
    valid_mask = flat_labels != -100
    if not bool(valid_mask.any()):
        return hidden_states.sum() * 0.0

    valid_hidden = shift_hidden.reshape(-1, shift_hidden.shape[-1])[valid_mask]
    valid_labels = flat_labels[valid_mask].long()
    total_tokens = valid_labels.numel()

    denom_t = None
    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            denom_t = num_items_in_batch.to(device=valid_hidden.device, dtype=torch.float32).clamp(min=1.0)
        else:
            denom_t = torch.tensor(float(num_items_in_batch), device=valid_hidden.device, dtype=torch.float32).clamp(min=1.0)

    if (
        liger_flce is not None
        and valid_hidden.is_cuda
        and getattr(lm_head, "bias", None) is None
        and hasattr(lm_head, "weight")
        and lm_head.weight.is_floating_point()
    ):
        w = lm_head.weight if lm_head.weight.dtype == valid_hidden.dtype else lm_head.weight.to(valid_hidden.dtype)
        mean_loss = liger_flce(w, valid_hidden.contiguous(), valid_labels.contiguous())
        if denom_t is not None:
            return mean_loss * (float(total_tokens) / denom_t)
        return mean_loss

    chunk = max(1, int(chunk_size))
    loss_sum = hidden_states.new_zeros((), dtype=torch.float32)
    for start in range(0, total_tokens, chunk):
        end = min(start + chunk, total_tokens)
        logits_chunk = lm_head(valid_hidden[start:end]).float()
        loss_sum = loss_sum + F.cross_entropy(logits_chunk, valid_labels[start:end], reduction="sum")
    if denom_t is not None:
        return loss_sum / denom_t
    return loss_sum / total_tokens


def apply_liger_to_molmo3(model) -> tuple[bool, str]:
    """Patch `Molmo3RMSNorm` and fused linear CE on `Molmo3ForConditionalGeneration` with Liger Triton ops."""
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        from liger_kernel.transformers.rms_norm import LigerRMSNormFunction
    except Exception:
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction
            from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        except Exception:
            return False, "not_installed"

    rms_params = list(inspect.signature(LigerRMSNormFunction.forward).parameters.values())[1:]

    def _call_liger_rms(x, w, eps: float):
        args = []
        for idx, p in enumerate(rms_params):
            if idx == 0:
                args.append(x)
            elif idx == 1:
                args.append(w)
            elif idx == 2:
                args.append(eps)
            elif p.name == "offset":
                args.append(0.0)
            elif p.name == "casting_mode":
                args.append("llama")
            elif p.name == "in_place":
                args.append(False)
            elif p.default is not inspect.Parameter.empty:
                args.append(p.default)
        return LigerRMSNormFunction.apply(*args)

    def _make_rms_forward(orig_fwd):
        def _fwd(self, hidden_states):
            if not hidden_states.is_cuda:
                return orig_fwd(hidden_states)
            eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
            return _call_liger_rms(hidden_states, self.weight, eps)

        return _fwd

    n_rms = 0
    for mod in model.modules():
        if type(mod).__name__ == "Molmo3RMSNorm" and not getattr(mod, "_t2a_liger_patched", False):
            mod.forward = types.MethodType(_make_rms_forward(mod.forward), mod)
            mod._t2a_liger_patched = True
            n_rms += 1

    model._t2a_liger_flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    return True, f"rmsnorm={n_rms}, flce=True"


def _rope_sin_cos_fallback(positions, dim: int, theta: float):
    import torch

    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float) / dim))
    freqs = positions.float()[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.sin(), emb.cos()


def _patch_molmo3_text_gc(transformer, parent_model=None, ckpt_skip_layers: int = 0) -> None:
    """Enable real gradient checkpointing inside `Molmo3TextModel.forward`."""
    if not hasattr(transformer, "gradient_checkpointing"):
        transformer.gradient_checkpointing = False
    if not hasattr(transformer, "_gradient_checkpointing_func"):
        transformer._gradient_checkpointing_func = None
    transformer._t2a_ckpt_skip_layers = max(0, int(ckpt_skip_layers))
    if getattr(transformer, "_t2a_gc_patched", False):
        return

    import torch

    mod = sys.modules.get(type(transformer).__module__)
    rope_sin_cos_fn = getattr(mod, "rope_sin_cos", None) or _rope_sin_cos_fallback

    def forward(self, x, position_ids, attention_mask, past_key_values):
        theta = getattr(self.config, "rope_theta", None)
        if theta is None:
            theta = (getattr(self.config, "rope_parameters", None) or {}).get("rope_theta", 5000000.0)
        sin, cos = rope_sin_cos_fn(position_ids, self.config.head_dim, float(theta))
        sin_u, cos_u = sin[:, None], cos[:, None]

        n_layers = len(self.blocks)
        skip_n = max(0, int(getattr(self, "_t2a_ckpt_skip_layers", 0)))
        gc_cutoff = max(0, n_layers - skip_n)
        gc_enabled = bool(
            getattr(self, "gradient_checkpointing", False)
            or (parent_model is not None and getattr(parent_model, "gradient_checkpointing", False))
        )
        gc_fn = getattr(self, "_gradient_checkpointing_func", None)
        if gc_fn is None and parent_model is not None:
            gc_fn = getattr(parent_model, "_gradient_checkpointing_func", None)
        if gc_fn is None:
            gc_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

        use_gc = bool(self.training and gc_enabled)
        mask_is_tensor = isinstance(attention_mask, torch.Tensor)
        for layer_idx, block in enumerate(self.blocks):
            if use_gc and layer_idx < gc_cutoff:
                if mask_is_tensor:
                    def _ckpt_call(h, s, c, m, _blk=block, _pkv=past_key_values):
                        return _blk(h, (s, c), m, _pkv)

                    x = gc_fn(_ckpt_call, x, sin_u, cos_u, attention_mask)
                else:
                    def _ckpt_call_nomask(h, s, c, _blk=block, _m=attention_mask, _pkv=past_key_values):
                        return _blk(h, (s, c), _m, _pkv)

                    x = gc_fn(_ckpt_call_nomask, x, sin_u, cos_u)
            else:
                x = block(x, (sin_u, cos_u), attention_mask, past_key_values)
        return x

    transformer.forward = types.MethodType(forward, transformer)
    transformer._t2a_gc_patched = True


def _patch_molmo3_encode_images(molmo_model) -> None:
    """Skip unused grounding image heads (`mask_affinity`, `subpatch_conv`) and freeze `vit` when appropriate."""
    if getattr(molmo_model, "_t2a_enc_patched", False) or not hasattr(molmo_model, "encode_images"):
        return
    import torch

    orig_encode = molmo_model.encode_images

    def encode_images(self, pixel_values, token_pooling, patch_pos_ids):
        if not getattr(self, "_t2a_fast_encode", False):
            return orig_encode(pixel_values, token_pooling, patch_pos_ids)

        B, T, N, D = pixel_values.shape
        dtype = self.vit.patch_embedding.weight.dtype
        pixels = pixel_values.reshape(B * T, N, D)
        if pixels.dtype == torch.uint8:
            pixels = pixels.float() / 255.0 * 2 - 1

        vit_trainable = any(p.requires_grad for p in self.vit.parameters())
        pos_trainable = hasattr(self, "subpatch_pos_embed") and any(
            p.requires_grad for p in self.subpatch_pos_embed.parameters()
        )
        with (torch.enable_grad() if vit_trainable else torch.no_grad()):
            hidden = self.vit(pixels.to(dtype))
            features = torch.cat([hidden[i] for i in self.vit_layers], -1).reshape(B, T * N, -1)
        if hasattr(self, "subpatch_pos_embed"):
            with (torch.enable_grad() if (vit_trainable or pos_trainable) else torch.no_grad()):
                features = features + self.subpatch_pos_embed(
                    patch_pos_ids.reshape(B, T * N, 3).clamp(min=0)
                ).to(features.dtype)

        valid = token_pooling >= 0
        batch_ix = torch.arange(B, device=features.device)[:, None, None]
        vit_features = features[batch_ix, token_pooling.clamp(min=0)] * valid[..., None].to(features.dtype)
        is_token = valid.any(-1)
        image_features = self.connector(vit_features[is_token], valid[is_token])
        return image_features, None, None, None

    molmo_model.encode_images = types.MethodType(encode_images, molmo_model)
    molmo_model._t2a_enc_patched = True


def _route_extra_kwargs(inner_model, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Split forward `**kwargs`: pass those the inner `Molmo3Model.forward` names, drop non-tensor flags, and
    raise on any other tensor (e.g. a processor output key we do not know) instead of silently discarding it."""
    if not kwargs:
        return {}
    import torch

    params = getattr(inner_model, "_t2a_forward_params", None)
    if params is None:
        try:
            sig = inspect.signature(inner_model.forward).parameters
            params = frozenset(
                n for n, p in sig.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
            )
        except (TypeError, ValueError):
            params = frozenset()
        try:
            inner_model._t2a_forward_params = params
        except Exception:
            pass

    passthrough: dict[str, Any] = {}
    unknown: list[str] = []
    for k, v in kwargs.items():
        if k in params:
            passthrough[k] = v
        elif isinstance(v, torch.Tensor) and k not in _IGNORABLE_TENSOR_KWARGS:
            unknown.append(k)
    if unknown:
        raise TypeError(
            f"Molmo3 forward got tensor inputs it would silently drop: {sorted(unknown)}. "
            "Map them in models/molmo3.py patch_molmo3_model() (processor output keys changed?)."
        )
    return passthrough


def _slice_hidden_for_logits(hidden_states, logits_to_keep):
    import torch

    if isinstance(logits_to_keep, slice):
        return hidden_states[:, logits_to_keep, :]
    if isinstance(logits_to_keep, int):
        if logits_to_keep <= 0:
            return hidden_states
        return hidden_states[:, -logits_to_keep:, :]
    if isinstance(logits_to_keep, torch.Tensor):
        return hidden_states[:, logits_to_keep, :]
    return hidden_states


def patch_molmo3_model(
    model,
    *,
    ce_chunk: int = 512,
    omit_logits_when_labels: bool = True,
    use_liger: bool = False,
    ckpt_skip_layers: int = 0,
):
    """Patch a `Molmo3ForConditionalGeneration` instance for SFT/RL training & memory efficiency."""
    import torch
    from transformers.modeling_outputs import CausalLMOutputWithPast

    model._t2a_ce_chunk = int(ce_chunk)
    model._t2a_omit_logits_when_labels = bool(omit_logits_when_labels)

    if use_liger:
        liger_ok, liger_msg = apply_liger_to_molmo3(model)
        model._t2a_liger_status = ("active:" if liger_ok else "fallback:") + liger_msg
    elif not hasattr(model, "_t2a_liger_status"):
        model._t2a_liger_status = "disabled"

    # Enable HF gradient checkpointing propagation on Molmo3 classes and instances.
    type(model).supports_gradient_checkpointing = True
    model.supports_gradient_checkpointing = True
    if not hasattr(model, "gradient_checkpointing"):
        model.gradient_checkpointing = False

    molmo_model = getattr(model, "model", None)
    if molmo_model is not None:
        type(molmo_model).supports_gradient_checkpointing = True
        molmo_model.supports_gradient_checkpointing = True
        if not hasattr(molmo_model, "gradient_checkpointing"):
            molmo_model.gradient_checkpointing = False
        _patch_molmo3_encode_images(molmo_model)
        if hasattr(molmo_model, "transformer"):
            _patch_molmo3_text_gc(molmo_model.transformer, parent_model=molmo_model, ckpt_skip_layers=ckpt_skip_layers)

    if getattr(model, "_t2a_molmo3_patched", False):
        return model

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        pixel_values=None,
        token_pooling=None,
        patch_pos_ids=None,
        input_point_ids=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        grounding_state=None,
        num_items_in_batch=None,
        cache=None,
        **kwargs,
    ):
        if past_key_values is None:
            past_key_values = cache  # newer transformers pass the KV cache as `cache=`
        if self.training or labels is not None:
            use_cache = False
        elif use_cache is None:
            use_cache = bool(getattr(self.config, "use_cache", True))

        past_len = 0 if past_key_values is None else past_key_values.get_seq_length()
        has_points = False
        if grounding_state is None and pixel_values is not None and past_len == 0 and input_ids is not None:
            g_ids = getattr(self.config, "grounding_token_ids", None)
            if g_ids:
                g_tensor = torch.tensor(g_ids, device=input_ids.device)
                has_points = bool(torch.isin(input_ids, g_tensor).any())

        passthrough = _route_extra_kwargs(self.model, kwargs)
        self.model._t2a_fast_encode = bool(grounding_state is None and not has_points)
        try:
            hidden, past_key_values = self.model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                pixel_values=pixel_values,
                token_pooling=token_pooling,
                patch_pos_ids=patch_pos_ids,
                input_point_ids=input_point_ids,
                grounding_state=grounding_state,
                use_cache=use_cache,
                **passthrough,
            )
        finally:
            self.model._t2a_fast_encode = False

        ln_f = self.model.transformer.ln_f
        normed_hidden = None
        loss = None
        if labels is not None:
            normed_hidden = ln_f(hidden)
            loss = chunked_causal_lm_loss(
                normed_hidden,
                labels.to(normed_hidden.device),
                self.lm_head,
                chunk_size=self._t2a_ce_chunk,
                liger_flce=getattr(self, "_t2a_liger_flce", None),
                num_items_in_batch=num_items_in_batch,
            )

        if labels is not None and self._t2a_omit_logits_when_labels:
            logits = None
        else:
            if normed_hidden is not None:
                sliced = _slice_hidden_for_logits(normed_hidden, logits_to_keep)
            else:
                sliced = ln_f(_slice_hidden_for_logits(hidden, logits_to_keep))
            logits = self.lm_head(sliced)

        if grounding_state is not None and getattr(grounding_state, "cache", None) is not None and logits is not None:
            logits = self.resolve_grounding(
                input_ids[:, -1],
                self.model.x_norm(hidden[:, -1]),
                logits,
                grounding_state,
            )
            grounding_state.prev_token = input_ids[:, -1]

        out = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
        )
        # transformers >= 5.2x renamed the generate-loop key `past_key_values` -> `cache`
        # (`_update_model_kwargs_for_generation` only reads outputs["cache"]). Without this
        # the KV cache is dropped after prefill and every decode step re-runs as a prefill.
        if past_key_values is not None and "cache" not in out:
            out["cache"] = past_key_values
        return out

    model.forward = types.MethodType(forward, model)
    model._t2a_molmo3_patched = True
    return model


def find_lora_targets(model, include_projector: bool = True) -> list[str]:
    """Return sorted `nn.Linear` module paths for LLM (+ optional connector), excluding vision & grounding."""
    import torch

    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        low = name.lower()
        parts = set(low.split("."))
        if any(bad in parts for bad in _VISION_EXCLUDE_PARTS) or any(
            bad in low
            for bad in (
                ".vit.",
                "vit.",
                "lm_head",
                "wte",
                "mtp",
                "siglip2",
                "vision_tower",
                "vision_model",
                "audio_tower",
                "subpatch_",
                "mask_affinity",
                "build_subpatch",
                "build_location",
            )
        ):
            continue
        is_proj = any(p in parts for p in _PROJECTOR_PARTS) and "blocks" not in parts and "patch_embed" not in parts
        if is_proj:
            if include_projector:
                targets.append(name)
            continue
        if ".visual." in low or low.startswith("visual.") or low.startswith("model.visual."):
            if (
                include_projector
                and any(p in low for p in ("connector", "merger", "projector", "proj"))
                and "blocks" not in low
                and "patch_embed" not in low
            ):
                targets.append(name)
            continue
        targets.append(name)
    return sorted(targets)


def lora_target_regex(model, include_projector: bool = False) -> str:
    """Build a PEFT `target_modules` regex covering only LLM (and optionally connector) linear layers."""
    leaf_names = sorted({n.split(".")[-1] for n in find_lora_targets(model, include_projector=include_projector)})
    if not leaf_names:
        raise RuntimeError("No target linear modules found for LoRA")
    blocked = (
        "vit|visual|vision|siglip2|lm_head|wte|embed|mtp|"
        "patch_k|patch_q|subpatch|loc_q|mask_q|mask_affinity|build_subpatch|build_location"
    )
    if not include_projector:
        blocked += "|connector|merger|projector"
    return rf"^(?!.*({blocked})).*\.({'|'.join(leaf_names)})$"


def _flatten_images(batch_images) -> list[Any]:
    flat = []
    for item in batch_images:
        if isinstance(item, (list, tuple)):
            flat.extend(item)
        elif item is not None:
            flat.append(item)
    return flat


def prepare_processor_inputs(
    processor,
    texts: list[str],
    batch_images: Any = None,
    *,
    padding: bool = True,
    return_tensors: str = "pt",
):
    """Call `processor` safely for Molmo3 (flat image list, no `padding` kwarg) and standard VLMs."""
    has_images = batch_images is not None and any(
        (len(x) > 0 if isinstance(x, (list, tuple)) else x is not None) for x in batch_images
    )
    if _is_molmo3_processor(processor):
        if not has_images:
            return processor(texts, return_tensors=return_tensors)
        flat = _flatten_images(batch_images)
        return processor(texts, images=flat, return_tensors=return_tensors)

    if not has_images:
        return processor(text=texts, padding=padding, return_tensors=return_tensors)
    return processor(text=texts, images=batch_images, padding=padding, return_tensors=return_tensors)


def compute_response_marker(processor) -> list[int]:
    """Find the token ID sequence marking the start of the assistant response."""
    tok = processor.tokenizer
    dummy = [{"role": "user", "content": [{"type": "text", "text": "HELLO_MARKER_XYZ"}]}]
    try:
        p_full = processor.apply_chat_template(dummy, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    except TypeError:
        p_full = processor.apply_chat_template(dummy, add_generation_prompt=True, tokenize=False)

    tail = None
    for anchor in ("<|im_start|>assistant", "<|begin_of_text|>assistant", "<|turn>model", "<|turn>"):
        idx = p_full.rfind(anchor)
        if idx != -1:
            tail = p_full[idx:]
            break
    if tail is None:
        idx = p_full.rfind("HELLO_MARKER_XYZ")
        if idx != -1:
            try:
                p_no_gen = processor.apply_chat_template(
                    dummy, add_generation_prompt=False, enable_thinking=False, tokenize=False
                )
            except TypeError:
                p_no_gen = processor.apply_chat_template(dummy, add_generation_prompt=False, tokenize=False)
            if p_full.startswith(p_no_gen):
                tail = p_full[len(p_no_gen):]
            else:
                tail = p_full[idx + len("HELLO_MARKER_XYZ"):]
    if not tail:
        tail = "<|im_start|>assistant\n"
    ids = tok.encode(tail, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Cannot encode response marker from tail={tail!r}")
    return ids


def collect_special_ids(processor, model_cfg=None) -> list[int]:
    """Collect special token IDs (pad/vision/grounding tokens) to mask out from SFT labels, keeping EOS."""
    tok = processor.tokenizer
    ids: set[int] = set()
    if isinstance(getattr(tok, "pad_token_id", None), int):
        ids.add(tok.pad_token_id)

    for obj in (processor, model_cfg):
        if obj is None:
            continue
        for list_attr in ("vision_token_ids", "grounding_token_ids"):
            vals = getattr(obj, list_attr, None)
            if isinstance(vals, (list, tuple, set)):
                for v in vals:
                    if isinstance(v, int):
                        ids.add(v)
        for attr in (
            "image_patch_id",
            "image_low_res_id",
            "image_col_id",
            "image_start_token_id",
            "low_res_image_start_token_id",
            "image_end_token_id",
            "frame_start_token_id",
            "frame_end_token_id",
            "point_patch_id",
            "point_subpatch_id",
            "point_loc_id",
            "seg_mask_id",
            "center_patch_id",
            "corresponding_patch_id",
            "boi_token_id",
            "image_token_id",
            "video_token_id",
            "eoi_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        ):
            v = getattr(obj, attr, None)
            if isinstance(v, int):
                ids.add(v)

    unk_id = getattr(tok, "unk_token_id", None)
    for tstr in (
        *_MOLMO3_VISION_TOKENS,
        *_MOLMO3_GROUNDING_TOKENS,
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ):
        tid = tok.convert_tokens_to_ids(tstr)
        if isinstance(tid, int) and tid != unk_id:
            ids.add(tid)

    # Stop tokens must stay supervised even when pad shares their id; padding is masked via attention_mask.
    for sid in stop_token_ids(tok):
        ids.discard(sid)

    return sorted(i for i in ids if i is not None)


def save_molmo3_processor(processor, out_dir: str) -> None:
    """Save processor and patch upstream `Molmo3Processor.save_pretrained` missing `auto_map` / `.py` files."""
    os.makedirs(out_dir, exist_ok=True)
    processor.save_pretrained(out_dir)
    if not _is_molmo3_processor(processor):
        return

    cfg_path = os.path.join(out_dir, "processor_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}
        auto_map = cfg.get("auto_map")
        if not isinstance(auto_map, dict) or "AutoProcessor" not in auto_map:
            cfg["auto_map"] = {"AutoProcessor": "processing_molmo3.Molmo3Processor"}
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, sort_keys=True)

    try:
        src_dir = os.path.dirname(inspect.getfile(type(processor)))
    except Exception:
        src_dir = ""
    if src_dir and os.path.isdir(src_dir):
        for fname in ("processing_molmo3.py", "configuration_molmo3.py", "modeling_molmo3.py"):
            src = os.path.join(src_dir, fname)
            dst = os.path.join(out_dir, fname)
            if os.path.isfile(src) and os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)


def _configure_processor(processor, img_tokens: int, max_crops: int | None) -> None:
    if _is_molmo3_processor(processor):
        processor.max_crops = int(max_crops) if max_crops is not None else (1 if int(img_tokens) <= 450 else 4)
        return
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "max_soft_tokens"):
        ip.max_soft_tokens = img_tokens
        return
    min_px, max_px = 128 * 32 * 32, 256 * 32 * 32
    sz = getattr(ip, "size", None)
    if isinstance(sz, dict):
        ip.size = {"shortest_edge": min_px, "longest_edge": max_px}
    elif sz is not None and hasattr(sz, "longest_edge"):
        sz.shortest_edge, sz.longest_edge = min_px, max_px
    if getattr(ip, "min_pixels", None) is not None:
        ip.min_pixels = min_px
    if getattr(ip, "max_pixels", None) is not None:
        ip.max_pixels = max_px


def _set_generation_stops(model, tok) -> None:
    """SFT ends every assistant turn with `<|im_end|>`; make `generate()` stop on it (and on eos)."""
    gen_cfg = getattr(model, "generation_config", None)
    stops = stop_token_ids(tok)
    if gen_cfg is None or not stops:
        return
    cur = gen_cfg.eos_token_id
    cur_list = [cur] if isinstance(cur, int) else list(cur or [])
    gen_cfg.eos_token_id = cur_list + [s for s in stops if s not in cur_list]
    if getattr(gen_cfg, "pad_token_id", None) is None and tok.pad_token_id is not None:
        gen_cfg.pad_token_id = tok.pad_token_id


def load_vlm(
    model_name: str = DEFAULT_MODEL,
    *,
    dtype: Any = "bfloat16",
    attn_implementation: str = "sdpa",
    device_map: Any = None,
    quant_4bit: bool = False,
    token: str | None = None,
    adapter_path: str = "",
    merge_adapter: bool = False,
    patch_for_train: bool = True,
    ce_chunk: int = 512,
    omit_logits_when_labels: bool = True,
    img_tokens: int = 280,
    max_crops: int | None = DEFAULT_MAX_CROPS,
    use_liger: bool = False,
    ckpt_skip_layers: int = 0,
):
    """Load VLM model + processor, automatically applying Molmo3 training patches and PEFT adapter if given."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None  # type: ignore

    is_m3 = is_molmo3(model_name)
    if isinstance(dtype, str):
        dt_name = _DTYPE_ALIASES.get(dtype, dtype)
        dt = getattr(torch, dt_name)
    else:
        dt = dtype

    proc_kw: dict[str, Any] = {"token": token}
    if is_m3:
        proc_kw["trust_remote_code"] = True
    processor = AutoProcessor.from_pretrained(model_name, **proc_kw)
    _configure_processor(processor, img_tokens, max_crops)
    tok = processor.tokenizer
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    resolved_attn = attn_implementation
    if is_m3:
        if resolved_attn == "auto" or resolved_attn.startswith("flash"):
            resolved_attn = "sdpa"
    elif resolved_attn == "auto":
        if torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None:
            resolved_attn = "flash_attention_2"
        else:
            resolved_attn = "sdpa"

    load_kw: dict[str, Any] = {
        "attn_implementation": resolved_attn,
        "token": token,
    }
    use_dtype_kw = is_m3
    if not use_dtype_kw:
        try:
            from transformers import PreTrainedModel

            use_dtype_kw = "dtype" in inspect.signature(PreTrainedModel.from_pretrained).parameters
        except Exception:
            use_dtype_kw = True
    load_kw["dtype" if use_dtype_kw else "torch_dtype"] = dt

    if device_map is not None:
        load_kw["device_map"] = device_map
    if is_m3:
        load_kw["trust_remote_code"] = True
    if quant_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dt,
            bnb_4bit_quant_storage=dt,
        )

    if AutoModelForImageTextToText is not None:
        try:
            model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kw)
        except Exception:
            if is_m3:
                raise
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)

    model._t2a_attn_impl = resolved_attn
    if is_m3 or is_molmo3(model):
        _set_generation_stops(model, tok)
    if (is_m3 or is_molmo3(model)) and patch_for_train:
        patch_molmo3_model(
            model,
            ce_chunk=ce_chunk,
            omit_logits_when_labels=omit_logits_when_labels,
            use_liger=use_liger,
            ckpt_skip_layers=ckpt_skip_layers,
        )

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        if merge_adapter:
            model = model.merge_and_unload()

    return model, processor
