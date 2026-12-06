"""2-Stage 1F1B Pipeline Parallelism for Molmo3 LoRA SFT across 2 GPUs (e.g., Kaggle 2x Tesla T4).

Stage 0 (`dev0`): `vit` (no_grad, frozen) + `subpatch_pos_embed` + `connector` (trainable) + `transformer.wte` + `transformer.blocks[:split]`.
Stage 1 (`dev1`): `transformer.blocks[split:]` + `transformer.ln_f` + frozen `lm_head` + chunked causal-LM loss.

True 1F1B overlap: Thread 0 feeds micro-batches through Stage 0 into bounded `fwd_q` without waiting for GPU 1,
while Thread 1 processes Stage 1 forward+backward and sends activation gradients back via `bwd_q`.
"""

from __future__ import annotations

import glob
import inspect
import json
import math
import os
import queue
import re
import shutil
import sys
import threading
import time
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from models.molmo3 import _rope_sin_cos_fallback, chunked_causal_lm_loss, save_molmo3_processor


_PIPE_BATCH_KEYS = frozenset({"input_ids", "attention_mask", "pixel_values", "token_pooling", "patch_pos_ids", "labels"})


def log(*args: Any) -> None:
    print(f"[pipe_2gpu {time.strftime('%H:%M:%S')}]", *args, flush=True)


class _ListDataset(Dataset):
    """Lightweight map-style dataset wrapping an in-memory list of dicts."""

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def _resolve_rope_fn(molmo_model: nn.Module):
    mod = sys.modules.get(type(molmo_model).__module__)
    fn = getattr(mod, "rope_sin_cos", None)
    return fn if fn is not None else _rope_sin_cos_fallback


def _get_create_causal_mask():
    try:
        from transformers.masking_utils import create_causal_mask

        return create_causal_mask, set(inspect.signature(create_causal_mask).parameters)
    except Exception:
        return None, set()


def _call_block_ckpt(block: nn.Module, h: torch.Tensor, sin_u: torch.Tensor, cos_u: torch.Tensor, mask: Any) -> torch.Tensor:
    if isinstance(mask, torch.Tensor):
        def _fn(x, s, c, m):
            out = block(x, (s, c), m, None)
            return out[0] if isinstance(out, tuple) else out

        return torch.utils.checkpoint.checkpoint(_fn, h, sin_u, cos_u, mask, use_reentrant=False)

    def _fn_nomask(x, s, c):
        out = block(x, (s, c), mask, None)
        return out[0] if isinstance(out, tuple) else out

    return torch.utils.checkpoint.checkpoint(_fn_nomask, h, sin_u, cos_u, use_reentrant=False)


def _call_block_direct(
    block: nn.Module,
    h: torch.Tensor,
    sin_u: torch.Tensor,
    cos_u: torch.Tensor,
    mask: Any,
    past_key_values=None,
) -> torch.Tensor:
    out = block(h, (sin_u, cos_u), mask, past_key_values)
    return out[0] if isinstance(out, tuple) else out


def _move_mask(mask: Any, dev: str | torch.device) -> Any:
    """Recursively move a causal mask tensor, dict of masks, or BlockMask-like object to `dev`."""
    if mask is None:
        return None
    if isinstance(mask, dict):
        return {k: _move_mask(v, dev) for k, v in mask.items()}
    if hasattr(mask, "to"):
        return mask.to(dev)
    return mask


def _align_sdpa_mask(mask: Any, dtype: torch.dtype) -> Any:
    """Convert 4D bool SDPA masks to 8-aligned floating-point bias so CUTLASS mem-efficient SDPA runs on T4 (sm_75)."""
    if not (isinstance(mask, torch.Tensor) and mask.ndim == 4 and dtype in (torch.float16, torch.bfloat16)):
        return mask
    B, H, Q, K = mask.shape
    K_aligned = ((K + 7) // 8) * 8
    if mask.dtype == torch.bool:
        neg = torch.finfo(dtype).min
        buf = torch.full((B, H, Q, K_aligned), neg, dtype=dtype, device=mask.device)
        buf[..., :K].masked_fill_(mask, 0.0)
        return buf[..., :K]
    if mask.dtype != dtype or mask.stride(-2) % 8 != 0 or mask.stride(-1) != 1:
        neg = torch.finfo(dtype).min
        buf = torch.full((B, H, Q, K_aligned), neg, dtype=dtype, device=mask.device)
        buf[..., :K].copy_(mask.to(dtype))
        return buf[..., :K]
    return mask


def _t2a_sdpa_attention_forward(module, q, k, v, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """SDPA without `enable_gqa=True` and preserving 8-aligned mask strides so T4 uses CUTLASS mem-efficient SDPA."""
    if q.shape[1] != k.shape[1]:
        n_rep = getattr(module, "num_key_value_groups", q.shape[1] // k.shape[1])
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
    if attention_mask is not None and isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4:
        if attention_mask.shape[-1] != k.shape[-2]:
            attention_mask = attention_mask[:, :, :, : k.shape[-2]]
        if attention_mask.dtype != q.dtype or attention_mask.stride(-2) % 8 != 0 or attention_mask.stride(-1) != 1:
            attention_mask = _align_sdpa_mask(attention_mask, q.dtype)
    is_causal = attention_mask is None and q.shape[-2] > 1
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=attention_mask, dropout_p=dropout, scale=scaling, is_causal=is_causal
    )
    return out.transpose(1, 2).contiguous(), None


def _register_t2a_sdpa(text_config: Any) -> None:
    """Switch `sdpa` on `text_config` to `t2a_sdpa` so HuggingFace's SDPA integration cannot fall back to MATH."""
    if getattr(text_config, "_attn_implementation", None) != "sdpa":
        return
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["t2a_sdpa"] = _t2a_sdpa_attention_forward
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

            if "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["t2a_sdpa"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
        except Exception:
            pass
        text_config._attn_implementation = "t2a_sdpa"
    except Exception:
        pass


def _clip_grad_norm_multidevice(params: list[nn.Parameter], max_norm: float) -> float:
    """Compute global L2 grad norm across multiple CUDA devices and clip in place."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    sq_sum = 0.0
    for g in grads:
        gn = float(g.detach().float().norm(2).item())
        sq_sum += gn * gn
    total_norm = math.sqrt(sq_sum)
    if max_norm > 0 and total_norm > max_norm:
        coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.detach().mul_(coef)
    return total_norm


class TwoStageMolmo3:
    """Partition `Molmo3ForConditionalGeneration` (wrapped in PeftModel or raw) across two devices."""

    def __init__(
        self,
        model: nn.Module,
        *,
        split: int = 18,
        dev0: str = "cuda:0",
        dev1: str = "cuda:1",
        use_gc: bool = True,
        ce_chunk: int = 256,
        compute_dtype: torch.dtype = torch.float16,
    ):
        self.model = model
        self.base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.molmo_model = self.base.model
        self.transformer = self.molmo_model.transformer
        self.config = self.base.config
        self.text_config = getattr(self.config, "text_config", self.transformer.config)
        self.dev0 = dev0
        self.dev1 = dev1
        self.use_gc = bool(use_gc)
        self.ce_chunk = int(ce_chunk)
        self.compute_dtype = compute_dtype
        self._rope_sin_cos = _resolve_rope_fn(self.molmo_model)
        self._create_causal_mask, self._causal_mask_params = _get_create_causal_mask()
        if self.compute_dtype in (torch.float16, torch.bfloat16) and str(self.dev0).startswith("cuda"):
            _register_t2a_sdpa(self.text_config)

        blocks = self.transformer.blocks
        n_layers = len(blocks)
        if not (1 <= split < n_layers):
            raise ValueError(f"split={split} out of range for {n_layers} layers")
        self.split = int(split)

        # Keep trainable LoRA weights in FP32 for GradScaler compatibility; keep frozen base in compute_dtype.
        self.trainable_params: list[nn.Parameter] = []
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
                self.trainable_params.append(p)
            elif p.is_floating_point():
                p.data = p.data.to(compute_dtype)

        self.vit = getattr(self.molmo_model, "vit", None)
        self.subpatch_pos_embed = getattr(self.molmo_model, "subpatch_pos_embed", None)
        self.connector = getattr(self.molmo_model, "connector", None)
        self.wte = self.transformer.wte
        self.blocks_s0 = blocks[: self.split]
        self.blocks_s1 = blocks[self.split :]
        self.ln_f = self.transformer.ln_f
        self.lm_head = self.base.lm_head

        if self.vit is not None:
            self.vit.to(dev0)
        if self.subpatch_pos_embed is not None:
            self.subpatch_pos_embed.to(dev0)
        if self.connector is not None:
            self.connector.to(dev0)
        self.wte.to(dev0)
        for blk in self.blocks_s0:
            blk.to(dev0)

        for blk in self.blocks_s1:
            blk.to(dev1)
        self.ln_f.to(dev1)
        self.lm_head.to(dev1)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)

    def _autocast(self, dev: str):
        if str(dev).startswith("cuda") and self.compute_dtype in (torch.float16, torch.bfloat16):
            return torch.amp.autocast("cuda", dtype=self.compute_dtype)
        return nullcontext()

    def _rope_and_mask(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        *,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        past_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        B, L = hidden.shape[:2]
        if position_ids is None:
            if attention_mask is not None and attention_mask.ndim == 2:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -L:]
            else:
                position_ids = torch.arange(past_len, past_len + L, device=hidden.device)[None].expand(B, -1)

        theta = getattr(self.text_config, "rope_theta", None)
        if theta is None:
            theta = (getattr(self.text_config, "rope_parameters", None) or {}).get("rope_theta", 5000000.0)
        head_dim = int(getattr(self.text_config, "head_dim", hidden.shape[-1] // max(1, int(getattr(self.text_config, "num_attention_heads", 1)))))
        sin, cos = self._rope_sin_cos(position_ids, head_dim, float(theta))
        sin_u, cos_u = sin[:, None], cos[:, None]

        mask: Any = attention_mask
        if self._create_causal_mask is not None and hasattr(self.molmo_model, "bidirectional_mask_fn"):
            mask_kwargs: dict[str, Any] = {
                "config": self.text_config,
                "inputs_embeds": hidden,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            }
            if "cache" in self._causal_mask_params:
                mask_kwargs["cache"] = past_key_values
            else:
                mask_kwargs["past_key_values"] = past_key_values
            if "cache_position" in self._causal_mask_params:
                mask_kwargs["cache_position"] = torch.arange(past_len, past_len + L, device=hidden.device)
            if past_len == 0 and input_ids is not None:
                mask_kwargs["or_mask_function"] = self.molmo_model.bidirectional_mask_fn(input_ids)
            mask = self._create_causal_mask(**mask_kwargs)
            mask = _align_sdpa_mask(mask, self.compute_dtype)
        elif hasattr(self.molmo_model, "_make_test_mask"):
            mask = self.molmo_model._make_test_mask(input_ids, attention_mask, past_len)

        return sin_u, cos_u, mask

    def _encode_images_s0(self, batch: dict[str, Any]) -> torch.Tensor:
        pv = batch["pixel_values"].to(self.dev0, non_blocking=True)
        tp = batch["token_pooling"].to(self.dev0, non_blocking=True)
        pos_ids = batch.get("patch_pos_ids")
        if pos_ids is not None:
            pos_ids = pos_ids.to(self.dev0, non_blocking=True)

        B, T, N, D = pv.shape
        pixels = pv.reshape(B * T, N, D)
        if pixels.dtype == torch.uint8:
            pixels = pixels.float() / 255.0 * 2 - 1

        vit_dtype = next(self.vit.parameters()).dtype
        with torch.no_grad():
            hidden = self.vit(pixels.to(vit_dtype))
            vit_layers = getattr(self.molmo_model, "vit_layers", [len(hidden) - 1])
            features = torch.cat([hidden[i] for i in vit_layers], -1).reshape(B, T * N, -1)
            if self.subpatch_pos_embed is not None and pos_ids is not None:
                features = features + self.subpatch_pos_embed(
                    pos_ids.reshape(B, T * N, 3).clamp(min=0)
                ).to(features.dtype)

        valid = tp >= 0
        batch_ix = torch.arange(B, device=features.device)[:, None, None]
        vit_features = features[batch_ix, tp.clamp(min=0)] * valid[..., None].to(features.dtype)
        is_token = valid.any(-1)
        return self.connector(vit_features[is_token], valid[is_token])

    def stage0_forward(self, batch: dict[str, Any], *, has_images: bool) -> torch.Tensor:
        unknown = sorted(k for k, v in batch.items() if torch.is_tensor(v) and k not in _PIPE_BATCH_KEYS)
        if unknown:
            raise TypeError(f"2-stage pipeline would silently drop batch tensors {unknown}; handle them in pipe_2gpu.py")
        input_ids = batch["input_ids"].to(self.dev0, non_blocking=True)
        attention_mask = batch["attention_mask"].to(self.dev0, non_blocking=True) if "attention_mask" in batch else None

        img_patch_id = getattr(self.config, "image_patch_id", None)
        img_low_id = getattr(self.config, "image_low_res_id", None)
        to_embed = (
            torch.where(input_ids == img_low_id, img_patch_id, input_ids)
            if (img_patch_id is not None and img_low_id is not None)
            else input_ids
        )
        x = self.wte(to_embed)

        if (
            has_images
            and self.vit is not None
            and self.connector is not None
            and batch.get("pixel_values") is not None
            and batch.get("token_pooling") is not None
            and img_patch_id is not None
        ):
            is_image = (input_ids == img_patch_id) | (input_ids == img_low_id) if img_low_id is not None else (input_ids == img_patch_id)
            if bool(is_image.any()):
                image_features = self._encode_images_s0(batch)
                n_tok = int(is_image.sum().item())
                n_feat = int(len(image_features))
                if n_tok != n_feat:
                    raise ValueError(f"Image features and image tokens mismatch: tokens={n_tok}, features={n_feat}")
                x = x.clone()
                x[is_image] = image_features.to(x.dtype)

        if self.use_gc and self.model.training and not x.requires_grad:
            x.requires_grad_(True)

        sin_u, cos_u, mask = self._rope_and_mask(x, input_ids, attention_mask, past_len=0)
        do_gc = bool(self.use_gc and self.model.training)
        for blk in self.blocks_s0:
            if do_gc:
                x = _call_block_ckpt(blk, x, sin_u, cos_u, mask)
            else:
                x = _call_block_direct(blk, x, sin_u, cos_u, mask)
        return x

    def stage1_forward_loss(
        self,
        h1: torch.Tensor,
        ids1: torch.Tensor,
        attention_mask_1: torch.Tensor | None,
        labels_1: torch.Tensor,
        *,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor:
        sin_u, cos_u, mask = self._rope_and_mask(h1, ids1, attention_mask_1, past_len=0)
        do_gc = bool(self.use_gc and self.model.training)
        hidden = h1
        for blk in self.blocks_s1:
            if do_gc:
                hidden = _call_block_ckpt(blk, hidden, sin_u, cos_u, mask)
            else:
                hidden = _call_block_direct(blk, hidden, sin_u, cos_u, mask)
        hidden = self.ln_f(hidden)
        return chunked_causal_lm_loss(
            hidden,
            labels_1,
            self.lm_head,
            chunk_size=self.ce_chunk,
            liger_flce=getattr(self.base, "_t2a_liger_flce", None),
            num_items_in_batch=num_items_in_batch,
        )

    def eval_forward_loss(self, batch: dict[str, Any], *, has_images: bool) -> tuple[float, int]:
        n_valid = int((batch["labels"][:, 1:] != -100).sum().item())
        if n_valid == 0:
            return 0.0, 0
        with torch.no_grad():
            with self._autocast(self.dev0):
                h0 = self.stage0_forward(batch, has_images=has_images)
            h1 = h0.to(self.dev1)
            ids1 = batch["input_ids"].to(self.dev1)
            mask1 = batch["attention_mask"].to(self.dev1) if "attention_mask" in batch else None
            labels1 = batch["labels"].to(self.dev1)
            with self._autocast(self.dev1):
                loss = self.stage1_forward_loss(
                    h1, ids1, mask1, labels1, num_items_in_batch=None
                )
        return float(loss.item()) * n_valid, n_valid

    def install_two_stage_inference_forward(self) -> None:
        """Install an inference `base.forward` spanning `dev0` -> `dev1` so `model.generate` works after SFT."""
        import types
        from transformers.cache_utils import DynamicCache
        from transformers.modeling_outputs import CausalLMOutputWithPast

        pipe = self

        def forward(
            self_base,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            pixel_values=None,
            token_pooling=None,
            patch_pos_ids=None,
            input_point_ids=None,
            use_cache=True,
            logits_to_keep=0,
            grounding_state=None,
            cache=None,
            **kwargs,
        ):
            if past_key_values is None:
                past_key_values = cache  # transformers >= 5.25 passes the KV cache as `cache=`
            use_cache = bool(use_cache if use_cache is not None else getattr(self_base.config, "use_cache", True))
            if use_cache and past_key_values is None:
                try:
                    past_key_values = DynamicCache(config=pipe.text_config)
                except TypeError:
                    past_key_values = DynamicCache()

            past_len = 0 if past_key_values is None else past_key_values.get_seq_length()
            is_prefill = past_len == 0
            has_images = is_prefill and pixel_values is not None

            with pipe._autocast(pipe.dev0):
                ids0 = input_ids.to(pipe.dev0)
                img_patch_id = getattr(pipe.config, "image_patch_id", None)
                img_low_id = getattr(pipe.config, "image_low_res_id", None)
                to_embed = (
                    torch.where(ids0 == img_low_id, img_patch_id, ids0)
                    if (img_patch_id is not None and img_low_id is not None)
                    else ids0
                )
                x0 = pipe.wte(to_embed)
                if (
                    has_images
                    and pipe.vit is not None
                    and pipe.connector is not None
                    and token_pooling is not None
                    and img_patch_id is not None
                ):
                    is_image = (ids0 == img_patch_id) | (ids0 == img_low_id) if img_low_id is not None else (ids0 == img_patch_id)
                    if bool(is_image.any()):
                        ie = pipe._encode_images_s0(
                            {
                                "pixel_values": pixel_values,
                                "token_pooling": token_pooling,
                                "patch_pos_ids": patch_pos_ids,
                            }
                        )
                        x0 = x0.clone()
                        x0[is_image] = ie.to(x0.dtype)

                mask0 = attention_mask.to(pipe.dev0) if attention_mask is not None else None
                pos0 = position_ids.to(pipe.dev0) if position_ids is not None else None
                sin0, cos0, cm0 = pipe._rope_and_mask(
                    x0, ids0 if is_prefill else None, mask0, position_ids=pos0,
                    past_key_values=past_key_values, past_len=past_len,
                )
                h0 = x0
                for blk in pipe.blocks_s0:
                    h0 = _call_block_direct(blk, h0, sin0, cos0, cm0, past_key_values=past_key_values)

            with pipe._autocast(pipe.dev1):
                h1 = h0.to(pipe.dev1)
                # Reuse pre-mutation Stage 0 RoPE & mask so Stage 1 doesn't observe layer-0's updated cache length.
                sin1 = sin0.to(pipe.dev1)
                cos1 = cos0.to(pipe.dev1)
                cm1 = _move_mask(cm0, pipe.dev1)
                for blk in pipe.blocks_s1:
                    h1 = _call_block_direct(blk, h1, sin1, cos1, cm1, past_key_values=past_key_values)
                if isinstance(logits_to_keep, slice):
                    h1 = h1[:, logits_to_keep, :]
                elif isinstance(logits_to_keep, int) and logits_to_keep > 0:
                    h1 = h1[:, -logits_to_keep:, :]
                elif isinstance(logits_to_keep, torch.Tensor):
                    h1 = h1[:, logits_to_keep, :]
                logits = pipe.lm_head(pipe.ln_f(h1))
                if logits.device != pipe.dev0:
                    logits = logits.to(pipe.dev0)

            out = CausalLMOutputWithPast(logits=logits, past_key_values=past_key_values)
            if past_key_values is not None and "cache" not in out:
                out["cache"] = past_key_values
            return out

        self.base.forward = types.MethodType(forward, self.base)


def run_1f1b_step(
    pipe: TwoStageMolmo3,
    step_batches: list[dict[str, Any]],
    *,
    has_images_list: list[bool],
    scaler: Any = None,
    max_in_flight: int = 2,
) -> tuple[float, dict[str, float]]:
    """Run one optimizer step of M micro-batches using 2-stage 1F1B pipelining over two worker threads."""
    m_batches = len(step_batches)
    if m_batches == 0:
        return 0.0, {"wall_ms": 0.0, "s0_ms": 0.0, "s1_ms": 0.0, "overlap": 1.0}

    total_valid_tokens = sum(int((mb["labels"][:, 1:] != -100).sum().item()) for mb in step_batches)
    total_valid_tokens = max(1, total_valid_tokens)

    fwd_q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(max_in_flight)))
    bwd_q: queue.Queue[Any] = queue.Queue()
    err_box: list[BaseException] = []
    abort_evt = threading.Event()
    saved_h0: dict[int, torch.Tensor] = {}
    step_losses: list[float] = [0.0] * m_batches
    timings = {"s0_ms": 0.0, "s1_ms": 0.0}

    def stage1_worker() -> None:
        try:
            if str(pipe.dev1).startswith("cuda"):
                torch.cuda.set_device(pipe.dev1)
            while not abort_evt.is_set():
                item = fwd_q.get()
                if item is None:
                    break
                idx, h1, ids1, mask1, labels1 = item
                t_a = time.perf_counter()
                h1.requires_grad_(True)
                with pipe._autocast(pipe.dev1):
                    loss = pipe.stage1_forward_loss(
                        h1, ids1, mask1, labels1, num_items_in_batch=total_valid_tokens
                    )
                step_losses[idx] = float(loss.detach().item())
                scaled = scaler.scale(loss) if scaler is not None else loss
                scaled.backward()
                dh0 = (h1.grad.detach() if h1.grad is not None else torch.zeros_like(h1)).to(
                    pipe.dev0, non_blocking=False
                )
                timings["s1_ms"] += (time.perf_counter() - t_a) * 1000.0
                bwd_q.put((idx, dh0))
        except BaseException as exc:
            err_box.append(exc)
            abort_evt.set()
            bwd_q.put(None)

    def stage0_worker() -> None:
        try:
            if str(pipe.dev0).startswith("cuda"):
                torch.cuda.set_device(pipe.dev0)
            sent = 0
            completed = 0
            while completed < m_batches and not abort_evt.is_set():
                while not abort_evt.is_set():
                    try:
                        b_item = bwd_q.get_nowait()
                    except queue.Empty:
                        break
                    if b_item is None:
                        abort_evt.set()
                        break
                    b_idx, dh0 = b_item
                    t_b = time.perf_counter()
                    h0_ref = saved_h0.pop(b_idx)
                    h0_ref.backward(dh0)
                    del h0_ref, dh0
                    timings["s0_ms"] += (time.perf_counter() - t_b) * 1000.0
                    completed += 1

                if abort_evt.is_set() or completed >= m_batches:
                    break

                if sent < m_batches and len(saved_h0) < max_in_flight:
                    t_f = time.perf_counter()
                    mb = step_batches[sent]
                    with pipe._autocast(pipe.dev0):
                        h0 = pipe.stage0_forward(mb, has_images=has_images_list[sent])
                    h1 = h0.detach().to(pipe.dev1, non_blocking=False)
                    ids1 = mb["input_ids"].to(pipe.dev1, non_blocking=False)
                    mask1 = mb["attention_mask"].to(pipe.dev1, non_blocking=False) if "attention_mask" in mb else None
                    labels1 = mb["labels"].to(pipe.dev1, non_blocking=False)
                    saved_h0[sent] = h0
                    timings["s0_ms"] += (time.perf_counter() - t_f) * 1000.0
                    sent += 1
                    fwd_q.put((sent - 1, h1, ids1, mask1, labels1))
                    if sent == m_batches:
                        fwd_q.put(None)
                else:
                    b_item = bwd_q.get()
                    if b_item is None:
                        abort_evt.set()
                        break
                    b_idx, dh0 = b_item
                    t_b = time.perf_counter()
                    h0_ref = saved_h0.pop(b_idx)
                    h0_ref.backward(dh0)
                    del h0_ref, dh0
                    timings["s0_ms"] += (time.perf_counter() - t_b) * 1000.0
                    completed += 1
        except BaseException as exc:
            err_box.append(exc)
            abort_evt.set()
        finally:
            if abort_evt.is_set():
                while not fwd_q.empty():
                    try:
                        fwd_q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    fwd_q.put_nowait(None)
                except queue.Full:
                    pass

    t_wall0 = time.perf_counter()
    th1 = threading.Thread(target=stage1_worker, daemon=True)
    th0 = threading.Thread(target=stage0_worker, daemon=True)
    th1.start()
    th0.start()
    th0.join()
    th1.join()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    if err_box:
        raise err_box[0]
    if saved_h0:
        raise RuntimeError(f"1F1B invariant violated: {len(saved_h0)} unfreed activations")

    overlap = (timings["s0_ms"] + timings["s1_ms"]) / max(wall_ms, 1e-3)
    return float(sum(step_losses)), {
        "wall_ms": round(wall_ms, 1),
        "s0_ms": round(timings["s0_ms"], 1),
        "s1_ms": round(timings["s1_ms"], 1),
        "overlap": round(overlap, 2),
    }


def _evaluate_val(pipe: TwoStageMolmo3, val_rows: list[dict[str, Any]], collator) -> float:
    if not val_rows:
        return 0.0
    pipe.model.eval()
    loss_sum = 0.0
    tok_sum = 0
    for r in val_rows:
        mb = collator([r])
        has_img = bool(r.get("images"))
        ls, nt = pipe.eval_forward_loss(mb, has_images=has_img)
        loss_sum += ls
        tok_sum += nt
    pipe.model.train()
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
    return loss_sum / max(1, tok_sum)


def _save_pipe_checkpoint(
    pipe: TwoStageMolmo3,
    processor,
    optimizer,
    scheduler,
    scaler,
    *,
    out_dir: str,
    step: int,
    epoch: float,
    log_history: list[dict[str, Any]],
    save_total_limit: int = 2,
) -> str:
    ckpt_dir = os.path.join(out_dir, f"checkpoint-{step}")
    tmp_dir = ckpt_dir + ".tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    pipe.model.save_pretrained(tmp_dir)
    save_molmo3_processor(processor, tmp_dir)
    with open(os.path.join(tmp_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "global_step": step,
                "epoch": round(epoch, 4),
                "log_history": log_history,
            },
            f,
            indent=2,
        )
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "log_history": log_history,
        },
        os.path.join(tmp_dir, "pipe_state.pt"),
    )
    with open(os.path.join(tmp_dir, ".ready"), "w", encoding="utf-8") as f:
        f.write("ok\n")
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    os.replace(tmp_dir, ckpt_dir)

    if save_total_limit > 0:
        cks = sorted(
            glob.glob(os.path.join(out_dir, "checkpoint-*")),
            key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0),
        )
        for old in cks[:-save_total_limit]:
            shutil.rmtree(old, ignore_errors=True)
    log(f"CKPT_READY checkpoint-{step}")
    return ckpt_dir


def train_pipe_2gpu(
    model,
    processor,
    *,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    collator,
    sys_text: str,
    args,
    compute_dtype: torch.dtype,
    attn_impl: str,
    liger_status: str,
) -> dict[str, Any]:
    """Run full SFT training loop on 2 GPUs with 1F1B pipeline parallelism."""
    from transformers.optimization import get_cosine_schedule_with_warmup

    from sft.sft_replay import DynamicTokenBatchSampler, estimate_row_tokens, run_eval_gen

    t0 = time.time()
    use_gc = args.grad_ckpt != "off"
    pipe = TwoStageMolmo3(
        model,
        split=args.pipe_split,
        dev0="cuda:0",
        dev1="cuda:1",
        use_gc=use_gc,
        ce_chunk=args.ce_chunk,
        compute_dtype=compute_dtype,
    )
    n_trainable = sum(p.numel() for p in pipe.trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    log(
        f"pipe_2gpu split={args.pipe_split}/{len(pipe.transformer.blocks)} in_flight={args.pipe_in_flight} "
        f"dtype={compute_dtype} gc={use_gc} trainable={n_trainable:,}/{n_total:,}"
    )

    try:
        optimizer = torch.optim.AdamW(
            pipe.trainable_params, lr=args.lr, weight_decay=args.weight_decay, fused=True
        )
    except Exception:
        optimizer = torch.optim.AdamW(pipe.trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=(compute_dtype == torch.float16))

    tok_per_img = getattr(args, "tokens_per_img", 410)
    if args.dynamic_batch:
        probe_sampler = DynamicTokenBatchSampler(
            n_images=[len(r.get("images") or []) for r in train_rows],
            lengths=[estimate_row_tokens(r, tokens_per_img=tok_per_img) for r in train_rows],
            max_tokens=args.max_batch_tokens,
            max_batch_size=args.max_batch_size,
            max_images=args.max_batch_images,
            seed=args.seed,
        )
        n_batches = len(probe_sampler)
        avg_bs = len(train_rows) / max(1, n_batches)
        grad_accum = (
            max(1, int(round(args.eff_batch_size / max(avg_bs, 1e-6))))
            if args.eff_batch_size > 0
            else int(args.grad_accum)
        )
        log(
            f"dynamic batch: {len(train_rows)} mẫu -> {n_batches} micro-batch "
            f"(tb {avg_bs:.2f} mẫu/batch, budget={args.max_batch_tokens}, max_bs={args.max_batch_size}, "
            f"max_imgs={args.max_batch_images}, grad_accum={grad_accum})"
        )
    else:
        n_batches = math.ceil(len(train_rows) / max(1, args.batch_size))
        avg_bs = float(args.batch_size)
        grad_accum = int(args.grad_accum)

    steps_per_epoch = max(1, math.ceil(n_batches / grad_accum))
    total_steps = max(1, math.ceil((n_batches / grad_accum) * args.epochs))
    n_warm = max(1, int(total_steps * args.warmup_ratio))
    scheduler = None
    if args.lr_scheduler == "wsd":
        try:
            from transformers.optimization import get_wsd_schedule

            n_dec = max(1, min(int(total_steps * 0.15), max(1, total_steps - n_warm - 1)))
            n_stable = max(0, total_steps - n_warm - n_dec)
            scheduler = get_wsd_schedule(
                optimizer, num_warmup_steps=n_warm, num_stable_steps=n_stable, num_decay_steps=n_dec
            )
        except Exception:
            log("WARN transformers chưa hỗ trợ get_wsd_schedule -> dùng cosine")
    if scheduler is None:
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=n_warm, num_training_steps=total_steps)

    global_step = 0
    start_epoch = 0.0
    log_history: list[dict[str, Any]] = []
    if args.resume:
        ps_path = os.path.join(args.resume, "pipe_state.pt")
        if os.path.exists(ps_path):
            st = torch.load(ps_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            if st.get("scaler") is not None:
                scaler.load_state_dict(st["scaler"])
            global_step = int(st.get("step", 0))
            start_epoch = float(st.get("epoch", 0.0))
            log_history = list(st.get("log_history") or [])
    start_step = global_step
    if args.resume and os.path.exists(os.path.join(args.resume, "pipe_state.pt")):
        ps_path = os.path.join(args.resume, "pipe_state.pt")
        log(
            f"resumed pipe_state from {ps_path} at step={global_step} "
            f"epoch={start_epoch:.4f} lr={scheduler.get_last_lr()[0]:.2e}"
        )

    def make_loader(ep_idx: int, skip_batches: int = 0) -> tuple[DataLoader, int]:
        ds = _ListDataset(train_rows)
        nw = int(args.num_workers)
        kw: dict[str, Any] = {
            "collate_fn": collator,
            "num_workers": nw,
            "pin_memory": True,
        }
        if nw > 0:
            kw["persistent_workers"] = False
            kw["prefetch_factor"] = 4
        if args.dynamic_batch:
            sampler = DynamicTokenBatchSampler(
                n_images=[len(r.get("images") or []) for r in train_rows],
                lengths=[estimate_row_tokens(r, tokens_per_img=tok_per_img) for r in train_rows],
                max_tokens=args.max_batch_tokens,
                max_batch_size=args.max_batch_size,
                max_images=args.max_batch_images,
                seed=args.seed + ep_idx,
            )
            if skip_batches > 0:
                sampler.batches = sampler.batches[skip_batches:]
                log(f"resume fast-skip: skipped {skip_batches} micro-batches in epoch {ep_idx} ({len(sampler.batches)} remaining)")
            kw["batch_sampler"] = sampler
            return DataLoader(ds, **kw), 0
        kw["batch_size"] = args.batch_size
        kw["shuffle"] = True
        return DataLoader(ds, **kw), skip_batches

    eval_metrics: dict[str, Any] = {}
    if val_rows and not args.resume and not args.dry_run:
        ev0 = _evaluate_val(pipe, val_rows, collator)
        eval_metrics["eval_loss_start"] = ev0
        log(f"step={global_step} eval_loss={ev0:.4f}")

    model.train()
    last_save_t = time.time()
    loss_acc = 0.0
    loss_cnt = 0
    wall_stop = (args.max_wall_min * 60.0) if getattr(args, "max_wall_min", 0.0) > 0 else 0.0
    stopped_early = False
    max_epochs = int(math.ceil(args.epochs))
    target_steps = 2 if args.dry_run else total_steps

    for ep_idx in range(int(start_epoch), max_epochs):
        if global_step >= target_steps or stopped_early:
            break
        skip_batches = (global_step - ep_idx * steps_per_epoch) * grad_accum if ep_idx == int(start_epoch) and global_step > 0 else 0
        loader, rem_skip = make_loader(ep_idx, skip_batches)
        it = iter(loader)
        for _ in range(max(0, rem_skip)):
            try:
                next(it)
            except StopIteration:
                break

        buf: list[dict[str, Any]] = []
        for batch in it:
            buf.append(batch)
            if len(buf) < grad_accum:
                continue
            optimizer.zero_grad(set_to_none=True)
            has_imgs = [bool(mb.get("pixel_values") is not None) for mb in buf]
            step_loss, stats = run_1f1b_step(
                pipe, buf, has_images_list=has_imgs, scaler=scaler, max_in_flight=args.pipe_in_flight
            )
            buf.clear()

            scaler.unscale_(optimizer)
            grad_norm = _clip_grad_norm_multidevice(pipe.trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            cur_epoch = global_step / steps_per_epoch
            loss_acc += step_loss
            loss_cnt += 1

            if global_step <= 3 or global_step == start_step + 1 or global_step % (1 if args.dry_run else 10) == 0:
                mean_l = loss_acc / max(1, loss_cnt)
                loss_acc, loss_cnt = 0.0, 0
                lr_val = scheduler.get_last_lr()[0]
                v0 = torch.cuda.max_memory_allocated(0) / 2**30
                v1 = torch.cuda.max_memory_allocated(1) / 2**30
                log(
                    f"step={global_step}/{target_steps} loss={mean_l:.4f} grad_norm={grad_norm:.3f} "
                    f"lr={lr_val:.2e} epoch={cur_epoch:.2f} | "
                    f"s0={stats['s0_ms']}ms s1={stats['s1_ms']}ms overlap={stats['overlap']}x "
                    f"vram=({v0:.1f},{v1:.1f})GB"
                )
                log_history.append(
                    {"step": global_step, "loss": round(mean_l, 4), "grad_norm": round(grad_norm, 3), "lr": lr_val}
                )

            if val_rows and args.eval_steps > 0 and global_step % args.eval_steps == 0:
                ev = _evaluate_val(pipe, val_rows, collator)
                eval_metrics["eval_loss"] = ev
                log(f"step={global_step} eval_loss={ev:.4f}")

            now = time.time()
            need_save = (not args.dry_run) and (
                (args.save_steps > 0 and global_step % args.save_steps == 0)
                or (args.save_min > 0 and (now - last_save_t) >= args.save_min * 60.0)
            )
            if need_save:
                _save_pipe_checkpoint(
                    pipe, processor, optimizer, scheduler, scaler,
                    out_dir=args.out, step=global_step, epoch=cur_epoch, log_history=log_history,
                )
                last_save_t = now

            if global_step >= target_steps:
                break
            if wall_stop > 0 and (now - t0) >= wall_stop:
                log(f"WARN reached max_wall_min={args.max_wall_min} at step={global_step} -> saving & exiting cleanly")
                stopped_early = True
                break

        if buf and global_step < target_steps and not stopped_early:
            optimizer.zero_grad(set_to_none=True)
            has_imgs = [bool(mb.get("pixel_values") is not None) for mb in buf]
            step_loss, stats = run_1f1b_step(
                pipe, buf, has_images_list=has_imgs, scaler=scaler, max_in_flight=args.pipe_in_flight
            )
            buf.clear()
            scaler.unscale_(optimizer)
            grad_norm = _clip_grad_norm_multidevice(pipe.trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            cur_epoch = global_step / steps_per_epoch
            log(f"step={global_step}/{target_steps} (epoch tail) loss={step_loss:.4f} grad_norm={grad_norm:.3f}")

    if not args.dry_run:
        _save_pipe_checkpoint(
            pipe, processor, optimizer, scheduler, scaler,
            out_dir=args.out, step=global_step, epoch=global_step / steps_per_epoch, log_history=log_history,
        )

    if val_rows and not args.dry_run:
        eval_metrics["eval_loss"] = _evaluate_val(pipe, val_rows, collator)
        log(f"final step={global_step} eval_loss={eval_metrics['eval_loss']:.4f}")

    model.save_pretrained(args.out)
    save_molmo3_processor(processor, args.out)
    with open(os.path.join(args.out, "system.txt"), "w", encoding="utf-8") as f:
        f.write(sys_text)

    gen_stats: dict[str, Any] = {}
    if args.eval_gen > 0 and val_rows:
        pipe.install_two_stage_inference_forward()
        gen_stats = run_eval_gen(
            model, processor, val_rows, sys_text,
            img_size=args.img_size, n_samples=args.eval_gen, out_path=os.path.join(args.out, "eval_gen.jsonl"),
        )

    peak_vram = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())]
    summary = {
        "done": True,
        "pipe_2gpu": True,
        "pipe_split": args.pipe_split,
        "global_step": global_step,
        "total_steps": target_steps,
        "stopped_early": stopped_early,
        "model": args.model,
        "attn_impl": attn_impl,
        "liger_status": liger_status,
        "dynamic_batch": bool(args.dynamic_batch),
        "avg_batch_size": round(avg_bs, 3),
        "grad_accum": grad_accum,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "eval_metrics": eval_metrics,
        "gen_stats": gen_stats,
        "peak_vram_gb": max(peak_vram) if peak_vram else 0.0,
        "peak_vram_per_gpu_gb": peak_vram,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "run_result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("SFT_OK", json.dumps(summary))
    return summary
