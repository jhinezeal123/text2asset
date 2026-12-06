"""Unit tests for 2-stage 1F1B pipeline parallelism (`sft/pipe_2gpu.py`) with Molmo3."""

from __future__ import annotations

import copy
import os
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PT not in sys.path:
    sys.path.insert(0, PT)

from models.molmo3 import chunked_causal_lm_loss  # noqa: E402
from sft.pipe_2gpu import TwoStageMolmo3, _align_sdpa_mask, _t2a_sdpa_attention_forward, run_1f1b_step  # noqa: E402


class _MockVit(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.patch_embedding = nn.Linear(d, d, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, pixels):
        return [torch.tanh(self.patch_embedding(pixels))]


class _MockSubpatchPosEmbed(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(3, d, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, pos):
        return self.proj(pos.float())


class _MockConnector(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc = nn.Linear(d, d, bias=True)

    def forward(self, vit_features, valid_mask):
        pooled = vit_features.mean(dim=-2)
        return self.fc(pooled)


class _MockMolmo3Block(nn.Module):
    def __init__(self, d: int, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.base_proj = nn.Linear(d, d, bias=False)
        for p in self.base_proj.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Linear(d, 4, bias=False)
        self.lora_b = nn.Linear(4, d, bias=False)
        nn.init.normal_(self.lora_b.weight, std=0.05)

    def forward(self, x, rope, attention_mask, past_key_values=None):
        if past_key_values is not None and hasattr(past_key_values, "record"):
            past_key_values.record(self.layer_idx, x.shape[1])
        sin_u, cos_u = rope
        rot = x * cos_u[:, 0] + sin_u[:, 0] * 0.01
        delta = torch.tanh(self.base_proj(rot)) + self.lora_b(self.lora_a(rot))
        if attention_mask is not None and attention_mask.ndim == 2:
            delta = delta * attention_mask[:, -delta.shape[1]:].unsqueeze(-1).to(delta.dtype)
        return x + 0.2 * delta


class _MockTextModel(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, text_cfg):
        super().__init__()
        self.config = text_cfg
        self.wte = nn.Embedding(vocab, d)
        for p in self.wte.parameters():
            p.requires_grad_(False)
        self.blocks = nn.ModuleList([_MockMolmo3Block(d, layer_idx=i) for i in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        for p in self.ln_f.parameters():
            p.requires_grad_(False)


class _MockMolmo3Model(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, cfg):
        super().__init__()
        self.config = cfg
        self.vit_layers = [0]
        self.vit = _MockVit(d)
        self.subpatch_pos_embed = _MockSubpatchPosEmbed(d)
        self.connector = _MockConnector(d)
        self.transformer = _MockTextModel(vocab, d, n_layers, cfg.text_config)

    def _make_test_mask(self, input_ids, attention_mask, past_len):
        return attention_mask


class _MockMolmo3(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 16, n_layers: int = 4):
        super().__init__()
        text_cfg = SimpleNamespace(head_dim=d, num_attention_heads=1, rope_theta=10000.0)
        self.config = SimpleNamespace(
            model_type="molmo3",
            image_patch_id=99,
            image_low_res_id=98,
            vision_token_ids=[99, 98],
            frame_start_token_id=97,
            text_config=text_cfg,
            use_cache=False,
        )
        self.model = _MockMolmo3Model(vocab, d, n_layers, self.config)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)


def _make_microbatches(rng_seed: int = 0, include_all_masked: bool = False):
    g = torch.Generator().manual_seed(rng_seed)
    mbs = []
    has_imgs = []
    for i in range(6):
        seq_len = 8 + (i % 3) * 2
        bsz = 1 if i % 2 == 0 else 2
        ids = torch.randint(0, 90, (bsz, seq_len), generator=g)
        mask = torch.ones((bsz, seq_len), dtype=torch.long)
        mask[:, 0] = 0  # exercise left-padding position_ids
        labels = ids.clone()
        labels[:, :3] = -100
        if include_all_masked and i == 3:
            labels[:, :] = -100
        is_img = i % 2 == 0
        has_imgs.append(is_img)
        if is_img:
            ids[:, 1:3] = 99
            labels[:, 1:3] = -100
            pv = torch.randn((bsz, 1, 4, 16), generator=g)
            tp = torch.tensor([[[0, 1, -1, -1], [2, 3, -1, -1]] for _ in range(bsz)], dtype=torch.long)
            pos = torch.zeros((bsz, 1, 4, 3), dtype=torch.long)
            mbs.append(
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "pixel_values": pv,
                    "token_pooling": tp,
                    "patch_pos_ids": pos,
                    "labels": labels,
                }
            )
        else:
            mbs.append({"input_ids": ids, "attention_mask": mask, "labels": labels})
    return mbs, has_imgs


def _reference_step(ref_model: _MockMolmo3, step_batches, has_imgs):
    from models.molmo3 import _rope_sin_cos_fallback

    total_valid = max(1, sum(int((mb["labels"][:, 1:] != -100).sum().item()) for mb in step_batches))
    ref_model.train()
    ref_model.zero_grad()
    loss_acc = 0.0
    m = ref_model.model
    tcfg = ref_model.config.text_config
    for mb, is_img in zip(step_batches, has_imgs):
        ids = mb["input_ids"]
        mask = mb["attention_mask"]
        labels = mb["labels"]
        x = m.transformer.wte(ids)
        if is_img:
            pv = mb["pixel_values"]
            tp = mb["token_pooling"]
            B, T, N, D = pv.shape
            with torch.no_grad():
                feats = m.vit(pv.reshape(B * T, N, D))[0].reshape(B, T * N, -1)
                feats = feats + m.subpatch_pos_embed(mb["patch_pos_ids"].reshape(B, T * N, 3))
            valid = tp >= 0
            bix = torch.arange(B)[:, None, None]
            vf = feats[bix, tp.clamp(min=0)] * valid[..., None].to(feats.dtype)
            is_tok = valid.any(-1)
            img_emb = m.connector(vf[is_tok], valid[is_tok])
            is_im = ids == ref_model.config.image_patch_id
            x = x.clone()
            x[is_im] = img_emb.to(x.dtype)
        pos_ids = (mask.long().cumsum(-1) - 1).clamp(min=0)
        sin, cos = _rope_sin_cos_fallback(pos_ids, tcfg.head_dim, tcfg.rope_theta)
        rope = (sin[:, None], cos[:, None])
        h = x
        for blk in m.transformer.blocks:
            h = blk(h, rope, mask)
        h = m.transformer.ln_f(h)
        loss = chunked_causal_lm_loss(h, labels, ref_model.lm_head, chunk_size=4, num_items_in_batch=total_valid)
        loss.backward()
        loss_acc += float(loss.item())
    grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if p.requires_grad}
    return loss_acc, grads


@pytest.mark.parametrize("use_gc", [False, True])
def test_1f1b_gradient_and_loss_parity(use_gc: bool):
    torch.manual_seed(123)
    base = _MockMolmo3(vocab=128, d=16, n_layers=4)
    pipe_model = copy.deepcopy(base)
    mbs, has_imgs = _make_microbatches(rng_seed=7, include_all_masked=False)

    ref_loss, ref_grads = _reference_step(base, mbs, has_imgs)

    pipe = TwoStageMolmo3(
        pipe_model, split=2, dev0="cpu", dev1="cpu", use_gc=use_gc, ce_chunk=4, compute_dtype=torch.float32
    )
    pipe_model.train()
    pipe_model.zero_grad()
    pipe_loss, _ = run_1f1b_step(pipe, mbs, has_images_list=has_imgs, scaler=None, max_in_flight=2)

    assert abs(pipe_loss - ref_loss) < 1e-5
    pipe_grads = {n: p.grad.detach().clone() for n, p in pipe_model.named_parameters() if p.requires_grad}
    assert set(pipe_grads) == set(ref_grads)
    for name in sorted(ref_grads):
        diff = float((pipe_grads[name] - ref_grads[name]).abs().max().item())
        assert diff < 1e-4, f"grad mismatch on {name}: max_abs_diff={diff}"


def test_1f1b_all_masked_microbatch():
    torch.manual_seed(456)
    base = _MockMolmo3(vocab=128, d=16, n_layers=4)
    pipe_model = copy.deepcopy(base)
    mbs, has_imgs = _make_microbatches(rng_seed=9, include_all_masked=True)

    ref_loss, ref_grads = _reference_step(base, mbs, has_imgs)

    pipe = TwoStageMolmo3(
        pipe_model, split=2, dev0="cpu", dev1="cpu", use_gc=True, ce_chunk=4, compute_dtype=torch.float32
    )
    pipe_model.train()
    pipe_model.zero_grad()
    pipe_loss, _ = run_1f1b_step(pipe, mbs, has_images_list=has_imgs, scaler=None, max_in_flight=2)

    assert torch.isfinite(torch.tensor(pipe_loss))
    assert abs(pipe_loss - ref_loss) < 1e-5
    for n, p in pipe_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float((p.grad - ref_grads[n]).abs().max().item()) < 1e-4


def test_1f1b_exception_no_deadlock():
    mbs, has_imgs = _make_microbatches(rng_seed=11)

    for fail_stage in (0, 1):
        model = _MockMolmo3(vocab=128, d=16, n_layers=4)
        pipe = TwoStageMolmo3(
            model, split=2, dev0="cpu", dev1="cpu", use_gc=False, ce_chunk=4, compute_dtype=torch.float32
        )

        def boom(*args, **kwargs):
            raise RuntimeError(f"injected failure stage {fail_stage}")

        target_layer = pipe.blocks_s0[0] if fail_stage == 0 else pipe.blocks_s1[0]
        target_layer.forward = boom
        model.train()
        with pytest.raises(RuntimeError, match=f"injected failure stage {fail_stage}"):
            run_1f1b_step(pipe, mbs, has_images_list=has_imgs, scaler=None, max_in_flight=2)


def test_two_stage_inference_forward():
    torch.manual_seed(789)
    model = _MockMolmo3(vocab=128, d=16, n_layers=4)
    pipe = TwoStageMolmo3(
        model, split=2, dev0="cpu", dev1="cpu", use_gc=False, ce_chunk=4, compute_dtype=torch.float32
    )
    pipe.install_two_stage_inference_forward()
    model.eval()
    mbs, _ = _make_microbatches(rng_seed=3)
    mb = mbs[0]
    out = model(
        input_ids=mb["input_ids"],
        attention_mask=mb["attention_mask"],
        pixel_values=mb["pixel_values"],
        token_pooling=mb["token_pooling"],
        patch_pos_ids=mb["patch_pos_ids"],
        logits_to_keep=2,
        use_cache=False,
    )
    assert out.logits.shape == (mb["input_ids"].shape[0], 2, 128)


def test_two_stage_inference_cache_and_mask():
    torch.manual_seed(987)
    model = _MockMolmo3(vocab=128, d=16, n_layers=4)
    pipe = TwoStageMolmo3(
        model, split=2, dev0="cpu", dev1="cpu", use_gc=False, ce_chunk=4, compute_dtype=torch.float32
    )

    class _FakeCache:
        def __init__(self):
            self.layer_lens: dict[int, int] = {}

        def record(self, layer_idx: int, n_new: int) -> None:
            self.layer_lens[layer_idx] = self.layer_lens.get(layer_idx, 0) + n_new

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.layer_lens.get(layer_idx, 0)

    mask_calls: list[dict] = []

    def _spy_mask(**kw):
        cache_obj = kw.get("cache")
        mask_calls.append({"kwargs": kw, "cache_len": cache_obj.get_seq_length() if cache_obj is not None else None})
        return kw.get("attention_mask")

    pipe._create_causal_mask = _spy_mask
    pipe._causal_mask_params = {
        "config",
        "inputs_embeds",
        "attention_mask",
        "position_ids",
        "cache",
        "cache_position",
        "or_mask_function",
    }
    pipe.molmo_model.bidirectional_mask_fn = lambda ids: None

    pipe.install_two_stage_inference_forward()
    model.eval()
    mbs, _ = _make_microbatches(rng_seed=3)
    mb = mbs[0]
    B, L = mb["input_ids"].shape

    fake_cache = _FakeCache()
    out1 = model(
        input_ids=mb["input_ids"],
        attention_mask=mb["attention_mask"],
        pixel_values=mb["pixel_values"],
        token_pooling=mb["token_pooling"],
        patch_pos_ids=mb["patch_pos_ids"],
        cache=fake_cache,
        use_cache=True,
    )
    assert out1.past_key_values is fake_cache and out1["cache"] is fake_cache
    assert len(mask_calls) == 1
    assert "cache" in mask_calls[0]["kwargs"] and "past_key_values" not in mask_calls[0]["kwargs"]
    assert mask_calls[0]["cache_len"] == 0
    assert fake_cache.layer_lens == {0: L, 1: L, 2: L, 3: L}

    next_ids = torch.randint(0, 90, (B, 1))
    next_mask = torch.cat([mb["attention_mask"], torch.ones((B, 1), dtype=torch.long)], dim=1)
    out2 = model(
        input_ids=next_ids,
        attention_mask=next_mask,
        cache=out1["cache"],
        pixel_values=None,
        use_cache=True,
    )
    assert out2["cache"] is fake_cache
    assert out2.logits.shape == (B, 1, 128)
    assert len(mask_calls) == 2
    assert mask_calls[1]["kwargs"]["cache"] is fake_cache
    assert mask_calls[1]["cache_len"] == L
    assert fake_cache.layer_lens == {0: L + 1, 1: L + 1, 2: L + 1, 3: L + 1}


def test_align_sdpa_mask_bool_to_aligned_fp16():
    mask = torch.tril(torch.ones((1, 1, 13, 13), dtype=torch.bool))
    out = _align_sdpa_mask(mask, torch.float16)
    assert out.shape == (1, 1, 13, 13)
    assert out.dtype == torch.float16
    assert out.stride(-1) == 1
    assert out.stride(-2) == 16 and out.stride(-2) % 8 == 0
    assert bool(out[mask].eq(0.0).all())
    assert bool(out[~mask].eq(torch.finfo(torch.float16).min).all())


def test_t2a_sdpa_attention_forward_gqa_and_mask():
    torch.manual_seed(0)
    mod = SimpleNamespace(num_key_value_groups=4)
    q = torch.randn(1, 8, 13, 16)
    k = torch.randn(1, 2, 13, 16)
    v = torch.randn(1, 2, 13, 16)
    mask = torch.tril(torch.ones((1, 1, 13, 13), dtype=torch.bool))

    out, _ = _t2a_sdpa_attention_forward(mod, q, k, v, mask, scaling=16 ** -0.5)
    assert out.shape == (1, 13, 8, 16)

    k_rep = k.repeat_interleave(4, dim=1)
    v_rep = v.repeat_interleave(4, dim=1)
    scores = torch.matmul(q, k_rep.transpose(2, 3)) * (16 ** -0.5)
    scores = scores.masked_fill(~mask, float("-inf"))
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_rep).transpose(1, 2).contiguous()
    assert torch.allclose(out, ref, atol=1e-5)


def test_pipe_resume_optimizer_scheduler_state(tmp_path):
    torch.manual_seed(2026)
    mbs, has_imgs = _make_microbatches(rng_seed=17)

    m1 = _MockMolmo3(vocab=128, d=16, n_layers=4)
    p1 = TwoStageMolmo3(m1, split=2, dev0="cpu", dev1="cpu", use_gc=False, ce_chunk=4, compute_dtype=torch.float32)
    opt1 = torch.optim.AdamW(p1.trainable_params, lr=1e-3, weight_decay=0.01)
    sched1 = torch.optim.lr_scheduler.LambdaLR(opt1, lambda step: max(0.1, 1.0 - 0.1 * step))

    m1.train()
    opt1.zero_grad(set_to_none=True)
    loss1, _ = run_1f1b_step(p1, mbs[:2], has_images_list=has_imgs[:2], scaler=None, max_in_flight=2)
    assert torch.isfinite(torch.tensor(loss1))
    opt1.step()
    sched1.step()

    ckpt = tmp_path / "pipe_state.pt"
    torch.save(
        {"step": 1, "epoch": 0.5, "optimizer": opt1.state_dict(), "scheduler": sched1.state_dict()},
        ckpt,
    )
    saved_model = copy.deepcopy(m1.state_dict())

    m2 = _MockMolmo3(vocab=128, d=16, n_layers=4)
    m2.load_state_dict(saved_model)
    p2 = TwoStageMolmo3(m2, split=2, dev0="cpu", dev1="cpu", use_gc=False, ce_chunk=4, compute_dtype=torch.float32)
    opt2 = torch.optim.AdamW(p2.trainable_params, lr=1e-3, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda step: max(0.1, 1.0 - 0.1 * step))

    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    opt2.load_state_dict(st["optimizer"])
    sched2.load_state_dict(st["scheduler"])
    assert sched2.get_last_lr() == pytest.approx(sched1.get_last_lr())

    before_params = [p.detach().clone() for p in p2.trainable_params]
    m2.train()
    opt2.zero_grad(set_to_none=True)
    loss2, _ = run_1f1b_step(p2, mbs[2:4], has_images_list=has_imgs[2:4], scaler=None, max_in_flight=2)
    assert torch.isfinite(torch.tensor(loss2))
    opt2.step()
    sched2.step()

    diffs = [float((p.detach() - b).abs().max().item()) for p, b in zip(p2.trainable_params, before_params)]
    assert max(diffs) > 1e-6
