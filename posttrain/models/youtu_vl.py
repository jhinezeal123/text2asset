"""Loader and training patches for tencent/Youtu-VL-4B-Instruct.

Fixes five inference-only assumptions in upstream `modeling_youtu_vl.py`:
1. `forward()` returns `loss=None` even when `labels` is provided -> chunked CE over valid tokens.
2. `forward()` raises `ValueError("Only support batch size = 1")` -> supports any `bs >= 1`.
3. `forward()` retains `self.dense_logits = logits` (~4.6 GB @ L=8192) -> cleared when disabled.
4. `forward()` materializes full `[B, L, 283386]` logits and ignores `logits_to_keep` -> honors
   `logits_to_keep` and optionally omits `logits` during SFT (`labels is not None`).
5. `YoutuModel` declares `supports_gradient_checkpointing = True` without calling
   `_gradient_checkpointing_func` -> patched cleanly when `self.gradient_checkpointing and self.training`.
6. Also skips `siglip2` on decode steps where `input_ids` has no `image_token_id`, and stubs
   `pydensecrf` when absent so Colab does not have to compile Cython extensions.
"""

from __future__ import annotations

import functools
import importlib.util
import inspect
import sys
import types
from typing import Any

DEFAULT_MODEL = "tencent/Youtu-VL-4B-Instruct"
TRANSFORMERS_SPEC = "transformers>=4.56.0,<=4.57.1"

_VISION_EXCLUDE_PARTS = (
    "lm_head",
    "embed_tokens",
    "mtp",
    "audio_tower",
    "vision_tower",
    "vision_model",
    "siglip2",
)


def is_youtu_vl(model_or_name: Any) -> bool:
    """Return True if `model_or_name` is a Youtu-VL model path/name, config, or model object."""
    if isinstance(model_or_name, str):
        return "youtu" in model_or_name.lower()
    cfg = getattr(model_or_name, "config", model_or_name)
    if getattr(cfg, "model_type", "") == "youtu_vl":
        return True
    name = getattr(cfg, "_name_or_path", "") or getattr(model_or_name, "name_or_path", "")
    return "youtu" in str(name).lower()


def ensure_pydensecrf_stub() -> bool:
    """Install a lightweight `pydensecrf` stub in `sys.modules` if the real package is absent."""
    if "pydensecrf" in sys.modules:
        return False
    try:
        if importlib.util.find_spec("pydensecrf") is not None:
            return False
    except (ImportError, ValueError):
        pass

    pkg = types.ModuleType("pydensecrf")
    densecrf_mod = types.ModuleType("pydensecrf.densecrf")
    utils_mod = types.ModuleType("pydensecrf.utils")

    class _StubDenseCRF2D:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("pydensecrf is stubbed; install pydensecrf for dense CRF")

    def _stub_unary_from_softmax(*args, **kwargs):
        raise RuntimeError("pydensecrf is stubbed; install pydensecrf for dense CRF")

    densecrf_mod.DenseCRF2D = _StubDenseCRF2D
    densecrf_mod.DIAG_KERNEL = 0
    densecrf_mod.NORMALIZE_SYMMETRIC = 0
    utils_mod.unary_from_softmax = _stub_unary_from_softmax

    pkg.densecrf = densecrf_mod
    pkg.utils = utils_mod
    sys.modules["pydensecrf"] = pkg
    sys.modules["pydensecrf.densecrf"] = densecrf_mod
    sys.modules["pydensecrf.utils"] = utils_mod
    return True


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


def apply_liger_to_youtu_vl(model) -> tuple[bool, str]:
    """Patch `YoutuRMSNorm`, `YoutuMLP` (SwiGLU), and fused linear CE on `YoutuVL` with Liger Triton ops."""
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        from liger_kernel.transformers.rms_norm import LigerRMSNormFunction
        from liger_kernel.transformers.swiglu import LigerSiLUMulFunction
    except Exception:
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction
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
            eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
            return _call_liger_rms(hidden_states, self.weight, eps)

        return _fwd

    def _make_mlp_forward(orig_fwd):
        def _fwd(self, x):
            if not x.is_cuda:
                return orig_fwd(x)
            return self.down_proj(LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x)))

        return _fwd

    n_rms = 0
    n_mlp = 0
    for mod in model.modules():
        cname = type(mod).__name__
        if cname == "YoutuRMSNorm" and not getattr(mod, "_t2a_liger_patched", False):
            mod.forward = types.MethodType(_make_rms_forward(mod.forward), mod)
            mod._t2a_liger_patched = True
            n_rms += 1
        elif cname == "YoutuMLP" and not getattr(mod, "_t2a_liger_patched", False):
            cfg = getattr(mod, "config", None)
            if getattr(cfg, "hidden_act", "silu") == "silu":
                mod.forward = types.MethodType(_make_mlp_forward(mod.forward), mod)
                mod._t2a_liger_patched = True
                n_mlp += 1

    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    model._t2a_liger_flce = flce
    return True, f"rmsnorm={n_rms}, swiglu={n_mlp}, flce=True"


def _patch_youtu_backbone_gc(backbone, ckpt_skip_layers: int = 0) -> None:
    """Enable real gradient checkpointing inside `YoutuModel.forward`."""
    if getattr(backbone, "_t2a_gc_patched", False):
        backbone._t2a_ckpt_skip_layers = max(0, int(ckpt_skip_layers))
        return
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPast

    backbone._t2a_ckpt_skip_layers = max(0, int(ckpt_skip_layers))

    # Resolve cache/mask helpers from the remote modeling module dynamically loaded by HF.
    mod = sys.modules.get(type(backbone).__module__)
    DynamicCache = getattr(mod, "DynamicCache", None)
    if DynamicCache is None:
        from transformers.cache_utils import DynamicCache  # type: ignore

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        instance_length=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        **flash_attn_kwargs,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if self.gradient_checkpointing and self.training:
            use_cache = False

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        layers = self.layers[: self.config.num_hidden_layers]
        n_layers = len(layers)
        skip_n = max(0, int(getattr(self, "_t2a_ckpt_skip_layers", 0)))
        gc_cutoff = max(0, n_layers - skip_n)
        use_gc = bool(self.gradient_checkpointing and self.training and hasattr(self, "_gradient_checkpointing_func"))
        for layer_idx, decoder_layer in enumerate(layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if use_gc and layer_idx < gc_cutoff:
                layer_fn = (
                    functools.partial(decoder_layer.__call__, **flash_attn_kwargs)
                    if flash_attn_kwargs
                    else decoder_layer.__call__
                )
                layer_outputs = self._gradient_checkpointing_func(
                    layer_fn,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    instance_length,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    instance_length=instance_length,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **flash_attn_kwargs,
                )
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    backbone.forward = types.MethodType(forward, backbone)
    backbone._t2a_gc_patched = True


def _slice_hidden_for_logits(hidden_states, logits_to_keep):
    import torch

    if isinstance(logits_to_keep, int):
        if logits_to_keep <= 0:
            return hidden_states
        return hidden_states[:, -logits_to_keep:, :]
    if isinstance(logits_to_keep, torch.Tensor):
        return hidden_states[:, logits_to_keep, :]
    return hidden_states


def patch_youtu_vl_model(
    model,
    *,
    ce_chunk: int = 512,
    disable_dense_logits: bool = True,
    omit_logits_when_labels: bool = True,
    use_liger: bool = False,
    ckpt_skip_layers: int = 0,
):
    """Patch a `YoutuVLForConditionalGeneration` instance for batched training & memory efficiency."""
    import torch
    from transformers.modeling_outputs import CausalLMOutputWithPast

    model._t2a_ce_chunk = int(ce_chunk)
    model._t2a_disable_dense_logits = bool(disable_dense_logits)
    model._t2a_omit_logits_when_labels = bool(omit_logits_when_labels)

    if use_liger:
        liger_ok, liger_msg = apply_liger_to_youtu_vl(model)
        model._t2a_liger_status = ("active:" if liger_ok else "fallback:") + liger_msg
    elif not hasattr(model, "_t2a_liger_status"):
        model._t2a_liger_status = "disabled"

    if getattr(model, "_t2a_youtu_patched", False):
        if hasattr(model, "model"):
            _patch_youtu_backbone_gc(model.model, ckpt_skip_layers=ckpt_skip_layers)
        return model

    if hasattr(model, "model"):
        _patch_youtu_backbone_gc(model.model, ckpt_skip_layers=ckpt_skip_layers)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        pixel_values=None,
        pixel_attention_mask=None,
        spatial_shapes=None,
        instance_length=None,
        coefficients=None,
        rope_deltas=None,
        cache_position=None,
        logits_to_keep=0,
        num_items_in_batch=None,
        **kwargs,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)

            if pixel_values is not None and input_ids is not None:
                image_mask_2d = input_ids == self.config.image_token_id
                if bool(image_mask_2d.any()):
                    pixel_values = pixel_values.type(self.siglip2.dtype)
                    image_embeds = self.siglip2(pixel_values, pixel_attention_mask, spatial_shapes).last_hidden_state
                    image_embeds = self.merger(image_embeds, spatial_shapes)

                    n_image_tokens = int(image_mask_2d.sum().item())
                    n_image_features = int(image_embeds.shape[0])
                    if n_image_tokens != n_image_features:
                        raise ValueError(
                            f"Image features and image tokens do not match: tokens={n_image_tokens}, "
                            f"features={n_image_features}"
                        )

                    image_mask = image_mask_2d.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

        outputs = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            instance_length=instance_length,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        loss = None
        if labels is not None:
            loss = chunked_causal_lm_loss(
                hidden_states,
                labels.to(hidden_states.device),
                self.lm_head,
                chunk_size=self._t2a_ce_chunk,
                liger_flce=getattr(self, "_t2a_liger_flce", None),
                num_items_in_batch=num_items_in_batch,
            )

        if labels is not None and self._t2a_omit_logits_when_labels:
            logits = None
        else:
            logits = self.lm_head(_slice_hidden_for_logits(hidden_states, logits_to_keep))

        if self._t2a_disable_dense_logits:
            self.dense_logits = None
        elif logits is not None and logits.shape[1] != 1:
            self.dense_logits = logits

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    model.forward = types.MethodType(forward, model)
    model._t2a_youtu_patched = True
    return model


def find_lora_targets(model, include_projector: bool = True) -> list[str]:
    """Return sorted `nn.Linear` module paths for LLM (+ optional projector), excluding vision encoders."""
    import torch

    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        low = name.lower()
        parts = set(low.split("."))
        if any(bad in parts for bad in _VISION_EXCLUDE_PARTS) or any(bad in low for bad in ("lm_head", "mtp", "siglip2", "vision_tower", "vision_model", "audio_tower")):
            continue
        is_proj = ("merger" in parts or "multi_modal_projector" in parts or "projector" in parts) and "blocks" not in parts and "patch_embed" not in parts
        if is_proj:
            if include_projector:
                targets.append(name)
            continue
        if ".visual." in low or low.startswith("visual.") or low.startswith("model.visual."):
            if include_projector and any(p in low for p in ("merger", "projector", "proj")) and "blocks" not in low and "patch_embed" not in low:
                targets.append(name)
            continue
        targets.append(name)
    return sorted(targets)


def lora_target_regex(model, include_projector: bool = False) -> str:
    """Build a PEFT `target_modules` regex covering only LLM (and optionally projector) linear layers."""
    leaf_names = sorted({n.split(".")[-1] for n in find_lora_targets(model, include_projector=include_projector)})
    if not leaf_names:
        raise RuntimeError("No target linear modules found for LoRA")
    blocked = "siglip2|visual|vision|lm_head|embed|mtp"
    if not include_projector:
        blocked += "|merger|projector"
    return rf"^(?!.*({blocked})).*\.({'|'.join(leaf_names)})$"


def _is_youtu_processor(processor) -> bool:
    ip = getattr(processor, "image_processor", None)
    return type(processor).__name__ == "YoutuVLProcessor" or hasattr(ip, "max_num_patches")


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
    max_image_patches: int = 36864,
    return_tensors: str = "pt",
):
    """Call `processor` safely for both Youtu-VL (flat uniform-size image list) and nested-list VLMs."""
    has_images = batch_images is not None and any(
        (len(x) > 0 if isinstance(x, (list, tuple)) else x is not None) for x in batch_images
    )
    if not has_images:
        return processor(text=texts, padding=padding, return_tensors=return_tensors)

    if _is_youtu_processor(processor):
        flat = _flatten_images(batch_images)
        sizes = {getattr(im, "size", None) for im in flat}
        sizes.discard(None)
        if len(sizes) > 1:
            raise ValueError(
                f"Youtu-VL requires identical image dimensions per batch for torch.stack, got {sorted(sizes)}"
            )
        return processor(
            text=texts,
            images=flat,
            max_image_patches=max_image_patches,
            padding=padding,
            return_tensors=return_tensors,
        )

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
    for anchor in ("<|begin_of_text|>assistant", "<|im_start|>assistant", "<|turn>model", "<|turn>"):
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
        tail = "<|begin_of_text|>assistant\n"
    ids = tok.encode(tail, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Cannot encode response marker from tail={tail!r}")
    return ids


def collect_special_ids(processor, model_cfg=None) -> list[int]:
    """Collect special token IDs (pad/image/video/vision delimiters) to mask out from SFT labels."""
    tok = processor.tokenizer
    ids = {tok.pad_token_id}
    for obj in (processor, model_cfg):
        if obj is None:
            continue
        for attr in (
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
    for tstr in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"):
        tid = tok.convert_tokens_to_ids(tstr)
        if isinstance(tid, int) and tid != getattr(tok, "unk_token_id", None):
            ids.add(tid)
    return sorted(i for i in ids if i is not None)


def _ensure_img_proc_patches(processor, img_tokens: int) -> None:
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "max_num_patches") and not hasattr(ip, "min_pixels"):
        ip.max_num_patches = max(int(img_tokens) * 4, 784)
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
    use_liger: bool = False,
    ckpt_skip_layers: int = 0,
):
    """Load VLM model + processor, automatically applying Youtu-VL patches and PEFT adapter if given."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    is_youtu = is_youtu_vl(model_name)
    if is_youtu:
        ensure_pydensecrf_stub()

    dt = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    proc_kw: dict[str, Any] = {"token": token}
    if is_youtu:
        proc_kw["trust_remote_code"] = True
    processor = AutoProcessor.from_pretrained(model_name, **proc_kw)
    _ensure_img_proc_patches(processor, img_tokens)
    tok = processor.tokenizer
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    resolved_attn = attn_implementation
    if resolved_attn == "auto":
        if torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None:
            resolved_attn = "flash_attention_2"
        else:
            resolved_attn = "sdpa"

    load_kw: dict[str, Any] = {
        "torch_dtype": dt,
        "attn_implementation": resolved_attn,
        "token": token,
    }
    if device_map is not None:
        load_kw["device_map"] = device_map
    if is_youtu:
        load_kw["trust_remote_code"] = True
    if quant_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dt,
            bnb_4bit_quant_storage=dt,
        )

    if is_youtu:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)
    else:
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)

    model._t2a_attn_impl = resolved_attn
    if is_youtu and patch_for_train:
        patch_youtu_vl_model(
            model,
            ce_chunk=ce_chunk,
            disable_dense_logits=True,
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
