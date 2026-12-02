"""Unit tests for Youtu-VL integration, multi-turn replay collation, and batched HF agent policy."""

from __future__ import annotations

import json
import os
import sys
import types

import numpy as np
import pytest
from PIL import Image

PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PT not in sys.path:
    sys.path.insert(0, PT)

from agent.run import run_sessions  # noqa: E402
from agent.session import Session, SessionConfig  # noqa: E402
from algo.prompting import configure_vision_processor  # noqa: E402
from models.youtu_vl import (  # noqa: E402
    DEFAULT_MODEL,
    chunked_causal_lm_loss,
    collect_special_ids,
    compute_response_marker,
    ensure_pydensecrf_stub,
    find_lora_targets,
    is_youtu_vl,
    lora_target_regex,
    patch_youtu_vl_model,
    prepare_processor_inputs,
)
from sft.sft_replay import ReplayCollator, prepare_turn_images  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 999

    def __init__(self):
        self._vocab = {
            "<|begin_of_text|>": 2,
            "<|end_of_text|>": 3,
            "<|vision_start|>": 4,
            "<|image_pad|>": 5,
            "<|vision_end|>": 6,
            "assistant\n": 7,
            "<|im_start|>assistant\n": 8,
            "<|video_pad|>": 9,
        }

    def convert_tokens_to_ids(self, s: str) -> int:
        return self._vocab.get(s, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "<|begin_of_text|>assistant\n":
            return [2, 7]
        if text == "<|im_start|>assistant\n":
            return [8]
        return [100 + (ord(c) % 50) for c in text]

    def __call__(self, texts, padding=True, return_tensors=None):
        rows = []
        for t in texts:
            seq = []
            # Tokenize marker and image placeholders explicitly for deterministic label masking tests.
            i = 0
            while i < len(t):
                matched = False
                for tok, tid in (
                    ("<|begin_of_text|>assistant\n", [2, 7]),
                    ("<|image_pad|>", [5]),
                    ("<|vision_start|>", [4]),
                    ("<|vision_end|>", [6]),
                    ("<|end_of_text|>", [3]),
                    ("<|begin_of_text|>", [2]),
                ):
                    if t.startswith(tok, i):
                        seq.extend(tid)
                        i += len(tok)
                        matched = True
                        break
                if not matched:
                    seq.append(100 + (ord(t[i]) % 50))
                    i += 1
            rows.append(seq)
        max_l = max(len(r) for r in rows)
        ids = np.zeros((len(rows), max_l), dtype=np.int64)
        mask = np.zeros((len(rows), max_l), dtype=np.int64)
        for idx, r in enumerate(rows):
            ids[idx, : len(r)] = r
            mask[idx, : len(r)] = 1
        return {"input_ids": _TensorProxy(ids), "attention_mask": _TensorProxy(mask)}


class _TensorProxy:
    """Minimal tensor-like container for pure-Python collation tests when torch is absent."""

    def __init__(self, arr: np.ndarray):
        self.arr = arr

    @property
    def shape(self):
        return self.arr.shape

    def dim(self):
        return self.arr.ndim

    def clone(self):
        return _TensorProxy(self.arr.copy())

    def sum(self):
        return int(self.arr.sum())

    def tolist(self):
        return self.arr.tolist()

    def __iter__(self):
        for i in range(self.arr.shape[0]):
            yield _TensorProxy(self.arr[i])

    def __eq__(self, other):
        return self.arr == other

    def __ne__(self, other):
        return _TensorProxy((self.arr != other).astype(np.int64))

    def __getitem__(self, item):
        res = self.arr[item]
        return _TensorProxy(res) if isinstance(res, np.ndarray) else res

    def __setitem__(self, key, value):
        self.arr[key] = value


class _FakeSiglip2ImageProcessor:
    def __init__(self):
        self.max_num_patches = 256
        self.unused_kwargs = ["size", "do_center_crop", "crop_size"]


class _YoutuVLProcessorFake:
    __qualname__ = "YoutuVLProcessor"

    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.image_processor = _FakeSiglip2ImageProcessor()
        self.last_images = None
        self.image_token_id = 5

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False, **kwargs):
        out = []
        for m in msgs:
            out.append(f"<|begin_of_text|>{m['role']}\n")
            for c in m["content"]:
                if c.get("type") == "image":
                    out.append("<|vision_start|><|image_pad|><|vision_end|>")
                else:
                    out.append(c.get("text", ""))
            out.append("<|end_of_text|>\n")
        if add_generation_prompt:
            out.append("<|begin_of_text|>assistant\n")
        return "".join(out)

    def __call__(self, text=None, images=None, max_image_patches=36864, padding=True, return_tensors="pt"):
        self.last_images = images
        return self.tokenizer(text, padding=padding, return_tensors=return_tensors)


_YoutuVLProcessorFake.__name__ = "YoutuVLProcessor"


def test_is_youtu_vl():
    assert is_youtu_vl(DEFAULT_MODEL)
    assert is_youtu_vl("/ckpt/youtu_vl_replay")
    assert not is_youtu_vl("Qwen/Qwen3.5-9B")
    cfg = types.SimpleNamespace(model_type="youtu_vl", _name_or_path="x")
    assert is_youtu_vl(cfg)


def test_pydensecrf_stub_importable():
    # Ensure stub works when pydensecrf is not installed locally.
    if "pydensecrf" not in sys.modules:
        stubbed = ensure_pydensecrf_stub()
        assert isinstance(stubbed, bool)
    import pydensecrf.densecrf as dcrf  # noqa: F401
    from pydensecrf.utils import unary_from_softmax  # noqa: F401


def test_prepare_processor_inputs_flattens_and_checks_sizes():
    proc = _YoutuVLProcessorFake()
    im4 = [Image.new("RGB", (448, 448), (10, 20, 30)) for _ in range(4)]
    im9 = [Image.new("RGB", (448, 448), (40, 50, 60)) for _ in range(9)]
    prepare_processor_inputs(proc, ["a", "b"], [im4, im9])
    assert isinstance(proc.last_images, list) and len(proc.last_images) == 13

    bad = [Image.new("RGB", (256, 256), (0, 0, 0))]
    with pytest.raises(ValueError, match="identical image dimensions"):
        prepare_processor_inputs(proc, ["a", "b"], [im4, bad])


def test_compute_response_marker_youtu_and_qwen():
    y_proc = _YoutuVLProcessorFake()
    assert compute_response_marker(y_proc) == [2, 7]

    class _QwenProc:
        tokenizer = _FakeTokenizer()

        def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False, **kwargs):
            return "<|im_start|>user\nHELLO_MARKER_XYZ<|im_end|>\n" + (
                "<|im_start|>assistant\n" if add_generation_prompt else ""
            )

    assert compute_response_marker(_QwenProc()) == [8]


def test_configure_vision_processor_preserves_siglip2():
    proc = _YoutuVLProcessorFake()
    configure_vision_processor(proc, 280)
    assert not hasattr(proc.image_processor, "size")
    assert proc.image_processor.max_num_patches == 1120


def _save_rgba(path: str, color=(200, 40, 40, 255), size=(256, 256)):
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    arr[size[1] // 4 : 3 * size[1] // 4, size[0] // 4 : 3 * size[0] // 4] = color
    Image.fromarray(arr, "RGBA").save(path)


def test_replay_turn_images_bg_aug_and_uniform_size(tmp_path):
    paths = []
    for i in range(4):
        p = str(tmp_path / f"ref_{i}.png")
        _save_rgba(p, color=(180, 60, 40, 255), size=(256, 256))
        paths.append(p)
    for i in range(4):
        p = str(tmp_path / f"ren_{i}.png")
        _save_rgba(p, color=(40, 120, 200, 255), size=(256, 256))
        paths.append(p)
    ov = str(tmp_path / "overlay.png")
    Image.new("RGB", (516, 516), (38, 38, 42)).save(ov)
    paths.append(ov)

    train_imgs = prepare_turn_images(paths, is_train=True, img_size=448, seed_key="car_0_t1")
    assert len(train_imgs) == 9
    assert all(im.mode == "RGB" and im.size == (448, 448) for im in train_imgs)
    # Render views 4..7 must keep neutral agent BG (226, 229, 233) at corners.
    assert train_imgs[4].getpixel((2, 2)) == (226, 229, 233)

    val_a = prepare_turn_images(paths, is_train=False, img_size=448, seed_key="house_0_t1", ref_bg="white")
    val_b = prepare_turn_images(paths, is_train=False, img_size=448, seed_key="house_0_t1", ref_bg="white")
    assert min(val_a[0].getpixel((2, 2))) >= 235
    assert np.array_equal(np.asarray(val_a[0]), np.asarray(val_b[0]))


def test_replay_collator_masking(tmp_path):
    paths = []
    for i in range(4):
        p = str(tmp_path / f"ref_{i}.png")
        _save_rgba(p)
        paths.append(p)
    proc = _YoutuVLProcessorFake()
    marker = compute_response_marker(proc)
    special = collect_special_ids(proc)
    coll = ReplayCollator(proc, "SYS", marker, special, img_size=448, max_len=4096)

    batch = coll(
        [
            {
                "id": "car_0_t00",
                "obs_text": "Turn 1",
                "target": "# @part body\nbox((1,1,1))",
                "images": paths,
                "is_train": True,
            },
            {
                "id": "car_0_t01",
                "obs_text": "Turn 2",
                "target": "# @done",
                "images": paths,
                "is_train": False,
            },
        ]
    )
    labels = batch["labels"].arr
    inp = batch["input_ids"].arr
    assert labels.shape == inp.shape
    # Prompt and special tokens must be -100; target tokens (>0) must remain supervised.
    for row_in, row_lab in zip(inp, labels):
        assert np.all(row_lab[row_in == 5] == -100)
        assert np.all(row_lab[row_in == 0] == -100)
        assert np.any(row_lab != -100)


def test_run_sessions_uses_act_batch(tmp_path):
    tdir = tmp_path / "t"
    tdir.mkdir()
    for az in (45, 135, 225, 315):
        _save_rgba(str(tdir / f"view_{az:03d}.png"), size=(64, 64))
        _save_rgba(str(tdir / f"color_{az:03d}.png"), size=(64, 64))
    task = {"id": "t0", "images": [str(tdir / f"color_{az:03d}.png") for az in (45, 135, 225, 315)], "target_dir": str(tdir)}
    sess = Session(task, SessionConfig(max_turns=2, stages=(("shape", 2),)))

    calls = []

    class _BatchedPolicy:
        def act_batch(self, obs_list, sessions):
            calls.append(len(obs_list))
            return [
                "# @part body\nbox((1,1,1))" if s.turn == 0 else "# @done"
                for s in sessions
            ]

    class _DummyRewarder:
        def score(self, items, **kw):
            od = str(tmp_path / "render_0")
            os.makedirs(od, exist_ok=True)
            for az in (45, 135, 225, 315):
                _save_rgba(os.path.join(od, f"view_{az:03d}.png"), size=(64, 64))
                _save_rgba(os.path.join(od, f"color_{az:03d}.png"), size=(64, 64))
            return [
                {"ok": True, "total": 0.9, "iou": 0.9, "sem": 0.9, "edge": 0.9, "f_5": 0.9, "tris": 10, "out_dir": od, "res": {"parts": []}}
                for _ in items
            ]

    run_sessions([sess], _BatchedPolicy(), _DummyRewarder(), str(tmp_path / "out"))
    assert calls == [1, 1]


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed locally")
def test_patch_youtu_vl_model_batched_loss_gc_and_lora():
    class _FakeSiglip2(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 8)

        @property
        def dtype(self):
            return self.proj.weight.dtype

        def forward(self, pixel_values, pixel_attention_mask, spatial_shapes):
            total_patches = int((spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum().item())
            x = pixel_values.reshape(-1, 4)[:total_patches]
            return types.SimpleNamespace(last_hidden_state=self.proj(x))

    class _FakeMerger(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 16))

        def forward(self, x, spatial_shapes):
            return self.mlp(x.reshape(-1, 4, 8).mean(dim=1))

    class _FakeDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_a_proj = nn.Linear(16, 8, bias=False)
            self.self_attn.q_b_proj = nn.Linear(8, 16, bias=False)
            self.self_attn.kv_a_proj_with_mqa = nn.Linear(16, 8, bias=False)
            self.self_attn.kv_b_proj = nn.Linear(8, 16, bias=False)
            self.self_attn.o_proj = nn.Linear(16, 16, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(16, 32, bias=False)
            self.mlp.up_proj = nn.Linear(16, 32, bias=False)
            self.mlp.down_proj = nn.Linear(32, 16, bias=False)

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            instance_length=None,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
        ):
            h = hidden_states + self.self_attn.o_proj(self.self_attn.q_b_proj(self.self_attn.q_a_proj(hidden_states)))
            h = h + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
            return (h,)

    class _FakeBackbone(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.embed_tokens = nn.Embedding(64, 16)
            self.layers = nn.ModuleList([_FakeDecoderLayer(), _FakeDecoderLayer()])
            self.norm = nn.LayerNorm(16)
            self.rotary_emb = lambda h, p: (torch.ones_like(h), torch.zeros_like(h))
            self.gradient_checkpointing = False

        def _update_causal_mask(self, *args):
            return None

        def _gradient_checkpointing_func(self, fn, *args):
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)

        def forward(self, *args, **kwargs):
            raise AssertionError("backbone.forward should be replaced by patch_youtu_vl_model")

    class _FakeYoutuVL(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(
                model_type="youtu_vl",
                vocab_size=64,
                image_token_id=5,
                num_hidden_layers=2,
                output_attentions=False,
                output_hidden_states=False,
                use_cache=False,
            )
            self.siglip2 = _FakeSiglip2()
            self.merger = _FakeMerger()
            self.model = _FakeBackbone(self.config)
            self.lm_head = nn.Linear(16, 64, bias=False)
            self.dense_logits = "stale"

    m = _FakeYoutuVL()
    patch_youtu_vl_model(m, ce_chunk=3, disable_dense_logits=True, omit_logits_when_labels=True)

    # Verify LoRA target selection excludes siglip2 and lm_head.
    t_no_proj = find_lora_targets(m, include_projector=False)
    t_with_proj = find_lora_targets(m, include_projector=True)
    assert all("siglip2" not in t and "lm_head" not in t for t in t_with_proj)
    assert any("merger.mlp" in t for t in t_with_proj)
    assert not any("merger" in t for t in t_no_proj)
    assert "q_a_proj" in lora_target_regex(m, include_projector=False)

    # Batch size 2 mixing 1 image (1 merged token) and 2 images (2 merged tokens).
    m.train()
    m.model.gradient_checkpointing = True
    input_ids = torch.tensor([[2, 5, 10, 11, 3], [2, 5, 5, 12, 3]])
    labels = torch.tensor([[-100, -100, 10, 11, 3], [-100, -100, -100, 12, 3]])
    spatial_shapes = torch.tensor([[2, 2], [2, 2], [2, 2]])
    pixel_values = torch.randn(3, 4, 4)
    pixel_mask = torch.ones(3, 4, dtype=torch.long)

    out = m(
        input_ids=input_ids,
        labels=labels,
        pixel_values=pixel_values,
        pixel_attention_mask=pixel_mask,
        spatial_shapes=spatial_shapes,
    )
    assert out.loss is not None and out.logits is None and m.dense_logits is None
    out.loss.backward()

    # Verify chunked CE loss matches reference F.cross_entropy exactly.
    h = torch.randn(2, 6, 16, requires_grad=True)
    lbl = torch.tensor([[-100, 1, 2, -100, 3, 4], [-100, -100, 5, 6, -100, -100]])
    loss_chunked = chunked_causal_lm_loss(h, lbl, m.lm_head, chunk_size=2)
    ref_logits = m.lm_head(h[:, :-1, :]).float().reshape(-1, 64)
    loss_ref = F.cross_entropy(ref_logits, lbl[:, 1:].reshape(-1), ignore_index=-100)
    assert torch.allclose(loss_chunked, loss_ref, atol=1e-5)

    # Verify logits_to_keep slicing when labels is None.
    m.eval()
    out_eval = m(input_ids=torch.tensor([[2, 10, 11]]), logits_to_keep=2)
    assert out_eval.loss is None and out_eval.logits.shape == (1, 2, 64)
