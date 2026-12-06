"""Unit tests for Molmo3 integration, chat template normalization, multi-turn replay collation, and agent policy."""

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
from algo.prompting import configure_vision_processor, render_template  # noqa: E402
from models.molmo3 import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    DEFAULT_MODEL,
    chunked_causal_lm_loss,
    collect_special_ids,
    compute_response_marker,
    find_lora_targets,
    is_molmo3,
    lora_target_regex,
    normalize_messages_for_molmo3,
    patch_molmo3_model,
    prepare_processor_inputs,
    save_molmo3_processor,
    stop_token_ids,
    turn_end_token,
)
from sft.sft_replay import (  # noqa: E402
    ReplayCollator,
    calibrate_image_tokens,
    drop_overlong,
    measure_row_tokens,
    prepare_turn_images,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _FakeMolmo3Tokenizer:
    pad_token_id = 151643
    eos_token_id = 151645
    eos_token = "<|im_end|>"
    unk_token_id = 999999

    def __init__(self):
        self._vocab = {
            "<|endoftext|>": 151643,
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<|im_start|>assistant\n": 151646,
            "<im_start>": 151936,
            "<im_end>": 151937,
            "<im_patch>": 151938,
            "<im_col>": 151939,
            "<low_res_im_start>": 151940,
            "<im_low>": 151942,
            "<frame_start>": 151943,
            "<frame_end>": 151944,
            "<|POINT_PATCH|>": 151950,
            "<|POINT_SUBPATCH|>": 151951,
            "<|POINT_LOC|>": 151952,
            "<|SEG_MASK|>": 151953,
            "<|CENTER_PATCH|>": 151954,
            "<|CORRESPONDING_PATCH|>": 151955,
            "<|image|>": 151960,
            "<|video|>": 151961,
        }

    def convert_tokens_to_ids(self, s: str) -> int:
        return self._vocab.get(s, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "<|im_start|>assistant\n":
            return [151646]
        seq = []
        i = 0
        ordered = sorted(self._vocab.items(), key=lambda kv: -len(kv[0]))
        while i < len(text):
            matched = False
            for tok, tid in ordered:
                if text.startswith(tok, i):
                    seq.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                seq.append(100 + (ord(text[i]) % 200))
                i += 1
        return seq

    def __call__(self, texts, return_tensors=None):
        rows = [self.encode(t, add_special_tokens=False) for t in texts]
        max_l = max(len(r) for r in rows)
        ids = np.full((len(rows), max_l), self.pad_token_id, dtype=np.int64)
        mask = np.zeros((len(rows), max_l), dtype=np.int64)
        # Left-pad like Molmo3Processor.
        for idx, r in enumerate(rows):
            if r:
                ids[idx, max_l - len(r) :] = r
                mask[idx, max_l - len(r) :] = 1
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


class _Molmo3ProcessorFake:
    __qualname__ = "Molmo3Processor"

    def __init__(self):
        self.tokenizer = _FakeMolmo3Tokenizer()
        self.max_crops = 8
        self.last_images = None

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
        out = []
        for ix, m in enumerate(msgs):
            role = m["role"]
            if role != ("user" if ix % 2 == 0 else "assistant"):
                raise ValueError("roles must alternate user/assistant, starting with user")
            content = m["content"]
            if isinstance(content, str):
                text = content
            else:
                text = ""
                for c in content:
                    kind = c.get("type")
                    if kind == "image":
                        text += "<|image|>"
                    elif kind == "video":
                        text += "<|video|>"
                    elif kind == "text":
                        text += c.get("text", "")
                    else:
                        raise ValueError(f"unknown content type {kind}")
            if role == "user":
                out.append(("<|im_end|>\n" if ix else "") + f"<|im_start|>user\n{text}<|im_end|>\n")
            else:
                out.append(f"<|im_start|>assistant\n{text}")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    def __call__(self, text, images=None, videos=None, grounding=None, return_tensors="pt"):
        if images is not None:
            for item in images:
                if isinstance(item, (list, tuple)):
                    raise TypeError("Molmo3Processor expects a flat list of images, not nested lists")
        self.last_images = list(images) if images is not None else None
        texts = [text] if isinstance(text, str) else list(text)
        expanded = []
        for t in texts:
            expanded.append(t.replace("<|image|>", "<low_res_im_start><im_low><im_end><im_start><im_patch><im_col><im_end>"))
        return self.tokenizer(expanded, return_tensors=return_tensors)

    def save_pretrained(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "processor_config.json"), "w", encoding="utf-8") as f:
            json.dump({"processor_class": "Molmo3Processor"}, f)


_Molmo3ProcessorFake.__name__ = "Molmo3Processor"


def test_is_molmo3():
    assert is_molmo3(DEFAULT_MODEL)
    assert is_molmo3("/ckpt/molmo3_replay")
    assert not is_molmo3("Qwen/Qwen3.5-9B")
    cfg = types.SimpleNamespace(model_type="molmo3", _name_or_path="x")
    assert is_molmo3(cfg)
    assert is_molmo3(_Molmo3ProcessorFake())


def test_normalize_messages_and_render_template_molmo3():
    proc = _Molmo3ProcessorFake()
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": "SYS_RULES"}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Make box"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "# @part body\nbox((1,1,1))"}]},
    ]
    norm = normalize_messages_for_molmo3(msgs)
    assert len(norm) == 2 and norm[0]["role"] == "user"
    # Images must stay before merged text.
    assert [c["type"] for c in norm[0]["content"]] == ["image", "image", "text"]
    assert norm[0]["content"][2]["text"].startswith("SYS_RULES\n\nMake box")

    train_txt = render_template(proc, msgs, add_generation_prompt=False)
    assert train_txt.endswith("<|im_end|>")
    assert "<|im_start|>user\n<|image|><|image|>SYS_RULES\n\nMake box<|im_end|>\n" in train_txt

    gen_txt = render_template(proc, msgs[:2], add_generation_prompt=True)
    assert gen_txt.endswith("<|im_start|>assistant\n")


def test_prepare_processor_inputs_flattens_without_padding_kwarg():
    proc = _Molmo3ProcessorFake()
    im4 = [Image.new("RGB", (378, 378), (10, 20, 30)) for _ in range(4)]
    im2 = [Image.new("RGB", (256, 320), (40, 50, 60)) for _ in range(2)]
    prepare_processor_inputs(proc, ["<|image|>" * 4, "<|image|>" * 2], [im4, im2], padding=True)
    assert isinstance(proc.last_images, list) and len(proc.last_images) == 6


def test_compute_response_marker_and_special_ids_molmo3():
    proc = _Molmo3ProcessorFake()
    assert compute_response_marker(proc) == [151646]
    special = collect_special_ids(proc)
    assert proc.tokenizer.pad_token_id in special
    assert 151938 in special  # <im_patch>
    assert 151950 in special  # <|POINT_PATCH|>
    assert proc.tokenizer.eos_token_id not in special


def test_configure_vision_processor_molmo3():
    proc = _Molmo3ProcessorFake()
    configure_vision_processor(proc, 280)
    assert proc.max_crops == 1
    configure_vision_processor(proc, 1024)
    assert proc.max_crops == 4


def test_save_molmo3_processor_preserves_auto_map(tmp_path):
    proc = _Molmo3ProcessorFake()
    out = tmp_path / "proc_out"
    save_molmo3_processor(proc, str(out))
    cfg = json.loads((out / "processor_config.json").read_text(encoding="utf-8"))
    assert cfg["auto_map"]["AutoProcessor"] == "processing_molmo3.Molmo3Processor"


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

    train_imgs = prepare_turn_images(paths, is_train=True, img_size=DEFAULT_IMG_SIZE, seed_key="car_0_t1")
    assert len(train_imgs) == 9
    assert all(im.mode == "RGB" and im.size == (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE) for im in train_imgs)
    assert train_imgs[4].getpixel((2, 2)) == (226, 229, 233)

    val_a = prepare_turn_images(paths, is_train=False, img_size=DEFAULT_IMG_SIZE, seed_key="house_0_t1", ref_bg="white")
    val_b = prepare_turn_images(paths, is_train=False, img_size=DEFAULT_IMG_SIZE, seed_key="house_0_t1", ref_bg="white")
    assert min(val_a[0].getpixel((2, 2))) >= 235
    assert np.array_equal(np.asarray(val_a[0]), np.asarray(val_b[0]))

    # Variable n_ref: 0 ref (only 4 renders on RENDER_BG) and 1 ref (1 augmented ref + 4 renders)
    zero_ref = prepare_turn_images(paths[4:8], is_train=True, img_size=DEFAULT_IMG_SIZE, seed_key="txt_0_t1", n_ref=0)
    assert len(zero_ref) == 4 and zero_ref[0].getpixel((2, 2)) == (226, 229, 233)
    one_ref = prepare_turn_images([paths[0]] + paths[4:8], is_train=False, img_size=DEFAULT_IMG_SIZE, seed_key="one_t1", ref_bg="white", n_ref=1)
    assert len(one_ref) == 5 and min(one_ref[0].getpixel((2, 2))) >= 235 and one_ref[1].getpixel((2, 2)) == (226, 229, 233)


def test_replay_collator_masking_left_pad(tmp_path):
    paths = []
    for i in range(4):
        p = str(tmp_path / f"ref_{i}.png")
        _save_rgba(p)
        paths.append(p)
    proc = _Molmo3ProcessorFake()
    marker = compute_response_marker(proc)
    special = collect_special_ids(proc)
    coll = ReplayCollator(proc, "SYS", marker, special, img_size=DEFAULT_IMG_SIZE, max_len=4096)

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
    for row_in, row_lab in zip(inp, labels):
        assert np.all(row_lab[row_in == 151938] == -100)  # <im_patch>
        assert np.all(row_lab[row_in == 151643] == -100)  # pad
        assert np.any(row_lab == 151645)  # <|im_end|> EOS must remain supervised!
        assert np.any(row_lab != -100)


class _PadIsEosTokenizer(_FakeMolmo3Tokenizer):
    """Qwen-base style: eos == pad == <|endoftext|>; the turn terminator <|im_end|> is a separate token."""

    eos_token = "<|endoftext|>"
    eos_token_id = 151643


def _ref_paths(tmp_path, n=4):
    out = []
    for i in range(n):
        p = str(tmp_path / f"ref_{i}.png")
        _save_rgba(p)
        out.append(p)
    return out


def test_stop_tokens_and_turn_end():
    tok = _PadIsEosTokenizer()
    assert turn_end_token(tok) == "<|im_end|>"
    assert stop_token_ids(tok) == [151645, 151643]
    proc = _Molmo3ProcessorFake()
    proc.tokenizer = tok
    special = collect_special_ids(proc)
    assert 151645 not in special and 151643 not in special  # stops never masked by id
    assert 151938 in special


def test_collator_keeps_stop_supervised_when_pad_equals_eos(tmp_path):
    proc = _Molmo3ProcessorFake()
    proc.tokenizer = _PadIsEosTokenizer()
    coll = ReplayCollator(proc, "SYS", compute_response_marker(proc), collect_special_ids(proc), max_len=4096)
    paths = _ref_paths(tmp_path)
    batch = coll(
        [
            {"id": "a", "obs_text": "Turn 1", "target": "# @part body\nbody = box(1, 1, 1)", "images": paths},
            {"id": "b", "obs_text": "Turn 2", "target": "# @done", "images": paths[:1], "is_train": False},
        ]
    )
    labels, inp, attn = batch["labels"].arr, batch["input_ids"].arr, batch["attention_mask"].arr
    assert np.all(labels[attn == 0] == -100)  # left padding masked by position
    assert np.any(inp == 151643)  # padding really present (row b is shorter)
    for row in labels:
        sup = row[row != -100]
        assert sup[-1] == 151645  # <|im_end|> is the last supervised token


def test_collator_raises_when_stop_not_supervised(tmp_path):
    proc = _Molmo3ProcessorFake()
    special = collect_special_ids(proc) + [151645]  # simulate the old bug: stop token masked
    coll = ReplayCollator(proc, "SYS", compute_response_marker(proc), special, max_len=4096)
    with pytest.raises(ValueError, match="never learn to finish"):
        coll([{"id": "a", "obs_text": "T", "target": "# @done", "images": _ref_paths(tmp_path, 1)}])


def test_measure_row_tokens_matches_collator_and_drop_overlong(tmp_path):
    proc = _Molmo3ProcessorFake()
    c0, tpi = calibrate_image_tokens(proc, DEFAULT_IMG_SIZE)
    assert (c0, tpi) == (0, 6)  # fake expands <|image|> (1 token) into 7 tokens
    paths = _ref_paths(tmp_path, 9)
    rows = [
        {"id": "short", "obs_text": "T", "target": "# @done", "images": paths[:4]},
        {"id": "long", "obs_text": "T" * 300, "target": "# @part a\n" + "a = box(1, 1, 1)\n" * 20, "images": paths},
    ]
    measured = measure_row_tokens(proc, rows, "SYS", c0, tpi)
    coll = ReplayCollator(proc, "SYS", compute_response_marker(proc), collect_special_ids(proc), max_len=0)
    for r, n in zip(rows, measured):
        assert int(coll([r])["attention_mask"].arr.sum()) == n

    for r, n in zip(rows, measured):
        r["n_tok"] = n
    assert [r["id"] for r in drop_overlong(rows, measured[0], "train")] == ["short"]
    assert len(drop_overlong(rows, 0, "train")) == 2

    # Collator safety net: drop the over-length row instead of truncating the batch.
    coll = ReplayCollator(proc, "SYS", compute_response_marker(proc), collect_special_ids(proc), max_len=measured[0])
    out = coll(rows)
    assert out["input_ids"].shape == (1, measured[0])
    with pytest.raises(ValueError, match="exceeds max_len"):
        coll(rows[1:])


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed locally")
def test_route_extra_kwargs_rejects_unknown_tensors():
    from models.molmo3 import _route_extra_kwargs

    class Inner:
        def forward(self, input_ids, token_type_ids=None):
            return input_ids

    inner = Inner()
    t = torch.zeros(1, 2)
    assert _route_extra_kwargs(inner, {"token_type_ids": t, "return_dict": True, "cache_position": t}) == {
        "token_type_ids": t
    }
    with pytest.raises(TypeError, match="image_grids"):
        _route_extra_kwargs(inner, {"image_grids": t})


def test_run_sessions_uses_act_batch(tmp_path):
    pytest.importorskip("wasmtime")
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
def test_patch_molmo3_model_batched_loss_gc_and_lora():
    class _FakeVit(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embedding = nn.Linear(4, 8)
            blk = nn.Module()
            blk.attention = nn.Module()
            blk.attention.wq = nn.Linear(8, 8)
            blk.attention.wk = nn.Linear(8, 8)
            blk.attention.wv = nn.Linear(8, 8)
            blk.attention.wo = nn.Linear(8, 8)
            blk.feed_forward = nn.Module()
            blk.feed_forward.w1 = nn.Linear(8, 16)
            blk.feed_forward.w2 = nn.Linear(16, 8)
            self.transformer = nn.Module()
            self.transformer.resblocks = nn.ModuleList([blk])

        def forward(self, pixels):
            h = self.patch_embedding(pixels)
            h = h + self.transformer.resblocks[0].attention.wo(self.transformer.resblocks[0].attention.wq(h))
            return [h]

    class _FakeConnector(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_pooling_2d = nn.Module()
            self.image_pooling_2d.wq = nn.Linear(8, 8)
            self.image_pooling_2d.wk = nn.Linear(8, 8)
            self.image_pooling_2d.wv = nn.Linear(8, 8)
            self.image_projector = nn.Module()
            self.image_projector.w1 = nn.Linear(8, 16, bias=False)
            self.image_projector.w2 = nn.Linear(16, 16, bias=False)
            self.image_projector.w3 = nn.Linear(8, 16, bias=False)

        def forward(self, to_pool, mask):
            q = self.image_pooling_2d.wq(to_pool.mean(dim=-2))
            return self.image_projector.w2(F.silu(self.image_projector.w1(q)) * self.image_projector.w3(q))

    class _FakeDecoderBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.att_proj = nn.Linear(16, 48, bias=False)
            self.attn_out = nn.Linear(16, 16, bias=False)
            self.ff_proj = nn.Linear(16, 64, bias=False)
            self.ff_out = nn.Linear(32, 16, bias=False)

        def forward(self, x, rope, attention_mask, past_key_values):
            q, _, _ = self.att_proj(x).chunk(3, dim=-1)
            x = x + self.attn_out(q)
            h, gate = self.ff_proj(x).chunk(2, dim=-1)
            return x + self.ff_out(F.silu(gate) * h)

    class _FakeTextModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.wte = nn.Embedding(64, 16)
            self.blocks = nn.ModuleList([_FakeDecoderBlock(), _FakeDecoderBlock()])
            self.ln_f = nn.LayerNorm(16)

        def forward(self, x, position_ids, attention_mask, past_key_values):
            raise AssertionError("transformer.forward should be replaced by patch_molmo3_model")

    class _FakeMolmo3Model(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.vit_layers = [0]
            self.vit = _FakeVit()
            self.subpatch_pos_embed = nn.Module()
            self.subpatch_pos_embed.proj = nn.Linear(3, 8)
            self.subpatch_pos_embed.forward = lambda pos: self.subpatch_pos_embed.proj(pos.float())
            self.connector = _FakeConnector()
            self.transformer = _FakeTextModel(cfg.text_config)
            self.x_norm = nn.LayerNorm(16)
            self.patch_k = nn.Linear(16, 8)
            self.patch_q = nn.Linear(16, 8)
            self.subpatch_q = nn.Linear(16, 8)
            self.loc_q = nn.Linear(16, 16)
            self.mask_q = nn.Linear(16, 24)
            self.subpatch_hidden = nn.Linear(8, 8)
            self.subpatch_loc_k = nn.Linear(8, 8)
            self.subpatch_conv = nn.Linear(8, 8)
            self.mask_affinity = nn.Linear(8, 8)
            self.build_subpatch_embeddings = nn.Linear(8, 16)
            self.build_location_embeddings = nn.Embedding(16, 16)
            self.mask_affinity_calls = 0

        def encode_images(self, pixel_values, token_pooling, patch_pos_ids):
            self.mask_affinity_calls += 1
            raise AssertionError("fast encode should bypass mask_affinity when grounding_state is None")

        def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
                    pixel_values=None, token_pooling=None, patch_pos_ids=None, input_point_ids=None,
                    grounding_state=None, use_cache=True):
            self.last_past_key_values = past_key_values
            B, L = input_ids.shape
            x = self.transformer.wte(input_ids)
            if pixel_values is not None:
                img_feat, _, _, _ = self.encode_images(pixel_values, token_pooling, patch_pos_ids)
                is_img = input_ids == self.config.image_patch_id
                x = x.clone()
                x[is_img] = img_feat.to(x.dtype)
            pos = torch.arange(L, device=input_ids.device)[None].expand(B, -1)
            hidden = self.transformer(x, pos, attention_mask, past_key_values)
            return hidden, past_key_values

    class _FakeMolmo3(nn.Module):
        supports_gradient_checkpointing = False

        def __init__(self):
            super().__init__()
            text_cfg = types.SimpleNamespace(head_dim=16, rope_theta=10000.0)
            self.config = types.SimpleNamespace(
                model_type="molmo3",
                vocab_size=64,
                image_patch_id=5,
                image_low_res_id=6,
                grounding_token_ids=[15, 16],
                num_hidden_layers=2,
                text_config=text_cfg,
                use_cache=True,
            )
            self.model = _FakeMolmo3Model(self.config)
            self.lm_head = nn.Linear(16, 64, bias=False)

    m = _FakeMolmo3()
    patch_molmo3_model(m, ce_chunk=3, omit_logits_when_labels=True)
    assert m.supports_gradient_checkpointing is True

    t_no_proj = find_lora_targets(m, include_projector=False)
    t_with_proj = find_lora_targets(m, include_projector=True)
    assert all("vit." not in t and "lm_head" not in t and "patch_k" not in t and "subpatch" not in t for t in t_with_proj)
    assert any("connector.image_projector.w1" in t for t in t_with_proj)
    assert not any("connector" in t for t in t_no_proj)
    assert "att_proj" in lora_target_regex(m, include_projector=False)
    assert "vit|" in lora_target_regex(m, include_projector=True)

    m.train()
    m.gradient_checkpointing = True
    m.model.gradient_checkpointing = True
    m.model.transformer.gradient_checkpointing = True
    m.model.transformer._gradient_checkpointing_func = lambda fn, *args: torch.utils.checkpoint.checkpoint(
        fn, *args, use_reentrant=False
    )

    input_ids = torch.tensor([[2, 5, 10, 11, 3], [2, 5, 5, 12, 3]])
    labels = torch.tensor([[-100, -100, 10, 11, 3], [-100, -100, -100, 12, 3]])
    pixel_values = torch.randn(2, 1, 4, 4)
    token_pooling = torch.tensor([[[0, 1, -1, -1], [-1, -1, -1, -1]], [[0, 1, -1, -1], [2, 3, -1, -1]]])
    patch_pos_ids = torch.zeros(2, 1, 4, 3, dtype=torch.long)

    out = m(
        input_ids=input_ids,
        labels=labels,
        pixel_values=pixel_values,
        token_pooling=token_pooling,
        patch_pos_ids=patch_pos_ids,
    )
    assert out.loss is not None and out.logits is None and m.model.mask_affinity_calls == 0
    out.loss.backward()

    h = torch.randn(2, 6, 16, requires_grad=True)
    lbl = torch.tensor([[-100, 1, 2, -100, 3, 4], [-100, -100, 5, 6, -100, -100]])
    loss_chunked = chunked_causal_lm_loss(h, lbl, m.lm_head, chunk_size=2)
    ref_logits = m.lm_head(h[:, :-1, :]).float().reshape(-1, 64)
    loss_ref = F.cross_entropy(ref_logits, lbl[:, 1:].reshape(-1), ignore_index=-100)
    assert torch.allclose(loss_chunked, loss_ref, atol=1e-5)

    m.eval()
    out_eval = m(input_ids=torch.tensor([[2, 10, 11]]), logits_to_keep=2)
    assert out_eval.loss is None and out_eval.logits.shape == (1, 2, 64)

    class _FakeCache:
        def get_seq_length(self):
            return 3

    fake_cache = _FakeCache()
    out_c = m(input_ids=torch.tensor([[2, 10, 11]]), cache=fake_cache, use_cache=True)
    assert m.model.last_past_key_values is fake_cache
    assert out_c.past_key_values is fake_cache and out_c["cache"] is fake_cache

    out_p = m(input_ids=torch.tensor([[2, 10, 11]]), past_key_values=fake_cache, use_cache=True)
    assert out_p["cache"] is fake_cache

    out_nc = m(input_ids=torch.tensor([[2, 10, 11]]), use_cache=False)
    assert out_nc.past_key_values is None and "cache" not in out_nc


def test_pack_parquet_and_sft_replay_loads_rgba_parquet_with_bg_aug(tmp_path):
    import io
    import pyarrow.parquet as pq
    from data.pack_parquet import convert_tar_or_dir, write_parquet_shards
    from sft.sft_replay import load_replay_dataset

    img_dir = tmp_path / "ds_dir" / "images" / "cad"
    img_dir.mkdir(parents=True)
    webp_bytes = []
    for i in range(4):
        ip = img_dir / f"v_{i}.webp"
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[16:48, 16:48] = (40 + i * 20, 160, 80, 255)
        Image.fromarray(arr, "RGBA").save(ip, "WEBP")
        webp_bytes.append(ip.read_bytes())

    ov_p = img_dir / "ov.png"
    Image.new("RGB", (64, 64), (200, 200, 200)).save(ov_p)

    ds_dir = tmp_path / "ds_dir"
    (ds_dir / "system.txt").write_text("REPLAY_SYS", encoding="utf-8")
    ds_rows = [
        {
            "id": "cad_0",
            "task": "cad_0",
            "source": "autogen_forma_v1",
            "category": "cad_assembly",
            "turn": 1,
            "kind": "add",
            "split": "train",
            "obs_text": "Turn 2 observation",
            "images": [f"images/cad/v_{i}.webp" for i in range(4)] * 2 + ["images/cad/ov.png"],
            "target": "# @part housing\nhousing = box(1, 1, 1) | color(0.7, 0.2, 0.2)",
        },
        {
            "id": "text_0",
            "task": "text_0",
            "source": "autogen_forma_v1",
            "category": "vessel_organic",
            "turn": 0,
            "kind": "first",
            "split": "val",
            "system": "CUSTOM_FORMA_SYS",
            "obs_text": "Build a vase",
            "images": [],
            "target": "# @part body\nbody = cyl(0.3, 0.8) | color(0.8, 0.8, 0.7)",
        },
    ]
    (ds_dir / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")

    pq_dir = tmp_path / "pq"
    res = convert_tar_or_dir(str(ds_dir), str(pq_dir), prefix="test_mix", shard_rows=1)
    assert res["rows"] == 2 and res["missing_images"] == 0 and len(res["shards"]) == 2

    t0 = pq.read_table(res["shards"][0]).to_pylist()[0]
    with Image.open(io.BytesIO(t0["img_bytes"][0])) as im:
        assert im.mode == "RGBA" and int(np.asarray(im.getchannel("A")).min()) == 0

    extra = write_parquet_shards([
        {"id": "qa_direct", "obs_text": "Q", "target": "# @part a\na = box(1, 1, 1)", "img_bytes": [], "img_names": [], "n_ref": 0},
        {"id": "one_ref", "obs_text": "Img", "target": "# @part a\na = box(1, 1, 1)", "img_bytes": webp_bytes[:1], "img_names": ["v_0.webp"], "n_ref": 1},
    ], str(tmp_path / "pq_single"), prefix="single", shard_rows=10)
    assert pq.read_table(extra[0]).num_rows == 2
    tr_s, _, _ = load_replay_dataset([str(tmp_path / "pq_single")], str(tmp_path / "work_single"))
    by_id_s = {r["id"]: r for r in tr_s}
    assert by_id_s["qa_direct"]["n_ref"] == 0 and by_id_s["one_ref"]["n_ref"] == 1

    tr, va, sys_txt = load_replay_dataset([str(pq_dir)], str(tmp_path / "work"))
    assert len(tr) == 1 and len(va) == 1
    assert tr[0]["system"] == "REPLAY_SYS" and tr[0]["raw_images"] is False and len(tr[0]["images"]) == 9 and tr[0]["n_ref"] is None
    assert va[0]["system"] == "CUSTOM_FORMA_SYS" and va[0]["images"] == []

    proc = _Molmo3ProcessorFake()
    coll = ReplayCollator(
        proc,
        sys_txt,
        compute_response_marker(proc),
        collect_special_ids(proc),
        img_size=378,
        max_len=4096,
        bg_aug_enabled=True,
    )
    for r in tr + va:
        r["is_train"] = (r["split"] == "train")
    batch = coll(tr + va)
    assert batch["labels"].shape == batch["input_ids"].shape
    assert len(proc.last_images) == 9
