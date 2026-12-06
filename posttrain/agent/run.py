"""Chạy vòng "nhìn rồi sửa từng bộ phận" trên nhiều task (các phiên đi đồng bộ theo lượt, chấm chung một pool).

  # model thật (endpoint OpenAI-compatible, vd molmo3-vllm / vllm):
  python agent/run.py --tasks data/targets/tasks.jsonl --out runs/a1 \
      --policy api --api http://localhost:8000/v1 --model allenai/Molmo3-4B [--turns 10] [--stages shape:7,color:3]
  # model nạp trực tiếp bằng HF (khuyến nghị cho Molmo3-4B, batch trên GPU):
  python agent/run.py --tasks data/targets/tasks.jsonl --out runs/a1 \
      --policy hf --model allenai/Molmo3-4B --adapter runs/sft_molmo3_replay [--batch-gen 4]
  # bắt đầu từ chương trình có sẵn (vd đầu ra một lượt của student) thay vì để model viết lượt đầu:
  python agent/run.py ... --init-from gen.jsonl          # jsonl {"id", "code"}
  # kiểm tra đường ống không cần model: oracle lắp dần chương trình đáp án theo bộ phận
  python agent/run.py ... --policy oracle --oracle gt.jsonl

Đầu ra <out>/:
  trajectories.jsonl  mỗi lượt: quan sát (văn bản + đường dẫn ảnh), đầu ra model, thay đổi, điểm trước/sau, lỗi, code
                      trước/sau → dữ liệu SFT đa lượt / EFT (các bước cải thiện) / KTO
  best.jsonl          chương trình tốt nhất của mỗi task
  sheets/<id>.png     mỗi lượt một hàng: ref 45° | render 45° | overlay — để xem bằng mắt (R-15)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from agent.auto import AutoConfig, drive  # noqa: E402
from agent.feedback import _font  # noqa: E402
from agent.params import _splice, color_sites, find_literals, rewrite  # noqa: E402
from agent.program import Program  # noqa: E402
from agent.session import Session, SessionConfig, evaluate, evaluate_fit  # noqa: E402
from algo.prompting import load_images, render_template  # noqa: E402
from models.molmo3 import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    DEFAULT_MAX_CROPS,
    DEFAULT_MODEL,
    is_molmo3,
    load_vlm,
    normalize_messages_for_molmo3,
    prepare_processor_inputs,
)
from sft import bg_aug  # noqa: E402


BG = (226, 229, 233)


def system_text(path: str | None = None) -> str:
    """System prompt = quy ước của dự án + bảng tra ngôn ngữ do lõi Forma tự in (forma_spec, khớp đúng phiên bản)."""
    from env.forma import spec
    base = open(path or os.path.join(HERE, "prompts", "system.txt"), encoding="utf-8").read().rstrip()
    if "# Forma-Pipe reference" in base:
        return base + "\n"
    return base + "\n\n# Forma-Pipe reference\n" + spec().strip() + "\n"


class OpenAIClient:
    """Minimal OpenAI-compatible chat client over stdlib urllib."""

    def __init__(self, api: str, model: str, key: str = "EMPTY", temperature: float = 0.8,
                 max_tokens: int = 6144, timeout: int = 900):
        self.api, self.model, self.key = api.rstrip("/"), model, key
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout

    def chat(self, messages, n: int = 1):
        body = {"model": self.model, "messages": messages, "n": n, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(
            self.api + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
                return [c["message"]["content"] or "" for c in out["choices"]]
            except Exception as e:
                if attempt == 2:
                    print("API lỗi:", e)
                    return [""] * n
                time.sleep(5 * (attempt + 1))


# ---------------------------------------------------------------------------------------------- chính sách
def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class ApiPolicy:
    """Gọi model qua endpoint OpenAI-compatible; mỗi lượt là một hội thoại mới (quan sát đã chứa đủ trạng thái)."""

    def __init__(self, client, sys_text: str, img_size: int = DEFAULT_IMG_SIZE, bg=BG):
        self.client, self.sys, self.size, self.bg = client, sys_text, img_size, bg

    def messages(self, obs) -> list:
        imgs = load_images(obs["images"], self.size, bg=self.bg)
        content = [{"type": "image_url", "image_url": {"url": _b64(im)}} for im in imgs]
        content.append({"type": "text", "text": obs["text"]})
        msgs = [{"role": "system", "content": self.sys}, {"role": "user", "content": content}]
        if is_molmo3(getattr(self.client, "model", "")):
            return normalize_messages_for_molmo3(msgs)
        return msgs

    def act(self, obs, session) -> str:
        return self.client.chat(self.messages(obs), n=1)[0]


def _agent_obs_images(paths: list[str], size: int, ref_bg: str, seed_key: str, n_ref: int | None = None) -> list:
    if not paths:
        return []
    k = min(4, len(paths)) if n_ref is None else max(0, min(int(n_ref), len(paths)))
    if not ref_bg or k == 0:
        return load_images(paths, size, bg=BG)
    import hashlib
    ref_rgbas = [bg_aug.to_rgba(p) for p in paths[:k]]
    seed = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    out = bg_aug.fixed_variant(ref_rgbas, kind=ref_bg, seed=seed, size=size)
    if len(paths) > k:
        out.extend(load_images(paths[k:], size, bg=BG))
    return out


class HFPolicy:
    """Chính sách chạy trực tiếp bằng HF Transformers (1 GPU hoặc pipeline 2 GPU qua --pipe-2gpu)."""

    def __init__(
        self,
        model_name: str,
        sys_text: str,
        *,
        adapter: str = "",
        img_size: int = DEFAULT_IMG_SIZE,
        max_crops: int = DEFAULT_MAX_CROPS,
        batch_size: int = 4,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        dtype: str = "bfloat16",
        ref_bg: str = "",
        pipe_2gpu: bool = False,
        pipe_split: int = 18,
        merge_adapter: bool = True,
    ):
        import torch

        self.sys = sys_text
        self.size = int(img_size)
        self.batch_size = max(1, int(batch_size))
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.ref_bg = ref_bg

        alias = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
        resolved_dtype = alias.get(str(dtype).lower(), str(dtype).lower())
        if resolved_dtype == "auto":
            if torch.cuda.is_available():
                resolved_dtype = "bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float16"
            else:
                resolved_dtype = "float32"
        if pipe_2gpu and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8 and resolved_dtype == "bfloat16":
            print("[HFPolicy] WARNING: GPU compute capability < 8.0 (T4 sm_75); switching dtype bfloat16 -> float16 for pipe_2gpu.", flush=True)
            resolved_dtype = "float16"

        do_merge = bool(adapter) and bool(merge_adapter)
        if pipe_2gpu:
            if torch.cuda.device_count() < 2:
                raise RuntimeError("HFPolicy pipe_2gpu=True requires at least 2 CUDA GPUs")
            from sft.pipe_2gpu import TwoStageMolmo3

            self.model, self.processor = load_vlm(
                model_name,
                dtype=resolved_dtype,
                attn_implementation="sdpa",
                device_map=None,
                adapter_path=adapter,
                merge_adapter=do_merge,
                patch_for_train=False,
                omit_logits_when_labels=False,
                max_crops=max_crops,
            )
            self._pipe = TwoStageMolmo3(
                self.model,
                split=int(pipe_split),
                dev0="cuda:0",
                dev1="cuda:1",
                use_gc=False,
                compute_dtype=getattr(torch, resolved_dtype),
            )
            self._pipe.install_two_stage_inference_forward()
            self.model.eval()
            self.model.config.use_cache = True
            self.processor.tokenizer.padding_side = "left"
            self._input_device = self._pipe.dev0
            print(
                f"[HFPolicy] model={model_name} adapter={adapter or '-'} dtype={resolved_dtype} "
                f"pipe_2gpu=True split={pipe_split} merged={do_merge}",
                flush=True,
            )
        else:
            self.model, self.processor = load_vlm(
                model_name,
                dtype=resolved_dtype,
                attn_implementation="sdpa",
                device_map="auto",
                adapter_path=adapter,
                merge_adapter=do_merge,
                patch_for_train=True,
                omit_logits_when_labels=False,
                max_crops=max_crops,
            )
            self._pipe = None
            self.model.eval()
            self.processor.tokenizer.padding_side = "left"
            self._input_device = next(self.model.parameters()).device

    def _prompt_and_images(self, obs, session) -> tuple[str, list]:
        imgs = _agent_obs_images(obs["images"], self.size, self.ref_bg, f"{session.id}_t{session.turn}", n_ref=obs.get("n_ref"))
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": self.sys}]},
            {"role": "user", "content": [{"type": "image"}] * len(imgs) + [{"type": "text", "text": obs["text"]}]},
        ]
        return render_template(self.processor, msgs, add_generation_prompt=True), imgs

    def act_batch(self, obs_list: list, sessions: list) -> list[str]:
        import torch

        if not obs_list:
            return []
        tok = self.processor.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        device = self._input_device
        out_texts: list[str] = []
        for i in range(0, len(obs_list), self.batch_size):
            chunk_obs = obs_list[i : i + self.batch_size]
            chunk_sess = sessions[i : i + self.batch_size]
            pairs = [self._prompt_and_images(o, s) for o, s in zip(chunk_obs, chunk_sess)]
            enc = prepare_processor_inputs(
                self.processor,
                [p for p, _ in pairs],
                [im for _, im in pairs],
                padding=True,
                return_tensors="pt",
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            gen_kw = {
                "max_new_tokens": self.max_tokens,
                "do_sample": self.temperature > 0,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if self.temperature > 0:
                gen_kw["temperature"] = self.temperature
            with torch.no_grad():
                gen_out = self.model.generate(**enc, **gen_kw)
            gen_ids = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
            for row in gen_ids[:, p_len:]:
                out_texts.append(tok.decode(row, skip_special_tokens=True))
        return out_texts

    def act(self, obs, session) -> str:
        return self.act_batch([obs], [session])[0]




class OraclePolicy:
    """Kiểm tra đường ống bằng chương trình đáp án (không cần model):
    giai đoạn hình: lượt 0 = setup + bộ phận đầu (màu xám), mỗi lượt sau thêm một bộ phận; lượt `error_at` gửi một khối
    lỗi (phải bị từ chối, giữ bản cũ); hết bộ phận → '# @done'. Giai đoạn màu: trả màu đúng cho 3 bộ phận mỗi lượt.
    perturb > 0: mọi hằng số liên tục bị lệch ±perturb (xen kẽ, xác định) → kiểm tra bước khớp số tự động."""

    def __init__(self, gt: dict, error_at: int = 2, perturb: float = 0.0):
        self.gt = {k: Program.parse(v) for k, v in gt.items()}
        self.error_at = error_at
        self.perturb = perturb
        self.added: dict = {}
        self.painted: dict = {}

    def grey(self, body: str) -> str:
        body = _splice(body, [(l, c, el, ec, "0.5, 0.5, 0.5" if kind == "args" else "(0.5, 0.5, 0.5)")
                              for l, c, el, ec, _, kind in color_sites(body)])
        if self.perturb:
            lits = [l for l in find_literals(body) if not l.frozen and not l.angle]
            body = rewrite(body, {l: l.value * (1 + self.perturb * (1 if i % 2 == 0 else -1))
                                  for i, l in enumerate(lits)})
        return body

    def act(self, obs, s: Session) -> str:
        p = self.gt[s.id]
        k = self.added.setdefault(s.id, 0)
        if s.stage == "shape":
            if s.turn == 0:
                self.added[s.id] = 1
                n, b = p.parts[0]
                return f"```forma\n{p.setup}\n# @part {n}\n{self.grey(b)}\n```"
            if s.turn == self.error_at:
                return "# @part broken\nthis_function_does_not_exist(1, 2)\n"
            if k >= len(p.parts):
                return "# @done"
            n, b = p.parts[k]
            self.added[s.id] = k + 1
            return f"# @part {n}\n{self.grey(b)}"
        done = self.painted.setdefault(s.id, 0)
        todo = p.parts[done:done + 3]
        if not todo:
            return "# @done"
        self.painted[s.id] = done + len(todo)
        return "\n".join(f"# @part {n}\n{b}" for n, b in todo)


# ---------------------------------------------------------------------------------------------- vòng lặp
def run_sessions(sessions: list, policy, rewarder, out_dir: str, init_codes: dict | None = None,
                 concurrency: int = 8, log=print, auto_cfg: AutoConfig | None = None, fit_rewarder=None):
    """auto_cfg + fit_rewarder: bật bước tự động sau mỗi lượt (tam giác → khớp số → khớp màu)."""
    os.makedirs(out_dir, exist_ok=True)
    ftraj = open(os.path.join(out_dir, "trajectories.jsonl"), "a", encoding="utf-8")
    init_codes = init_codes or {}
    active = list(sessions)
    step = 0
    while active:
        obs = [s.observe() for s in active]
        need = [i for i, s in enumerate(active) if not (s.turn == 0 and s.id in init_codes)]
        texts = [None] * len(active)
        for i, s in enumerate(active):
            if i not in need:
                texts[i] = init_codes[s.id]
        if need:
            if hasattr(policy, "act_batch"):
                replies = policy.act_batch([obs[i] for i in need], [active[i] for i in need])
                for i, t in zip(need, replies):
                    texts[i] = t
            else:
                with ThreadPoolExecutor(max(1, concurrency)) as ex:
                    for i, t in zip(need, ex.map(lambda i: policy.act(obs[i], active[i]), need)):
                        texts[i] = t
        items, owners = [], []
        for i, s in enumerate(active):
            code = s.prepare(texts[i] or "")
            s._pending["rec"].update(obs_text=obs[i]["text"], obs_images=obs[i]["images"])
            if code is not None:
                owners.append(i)
                items.append((s.task, code))
        evs = evaluate(rewarder, items, tag=f"s{step}")
        got = dict(zip(owners, evs))
        for i, s in enumerate(active):
            s.commit(got.get(i), finish=False)
        if auto_cfg is not None and fit_rewarder is not None:
            jobs = {}
            for i, s in enumerate(active):
                g = s.auto_job(auto_cfg)
                if g is not None:
                    jobs[i] = (g, s.task)
            if jobs:
                done = drive(jobs, {"full": lambda it, tag: evaluate(rewarder, it, f"s{step}{tag}"),
                                    "fit": lambda it, tag: evaluate_fit(fit_rewarder, it, f"s{step}{tag}")}, log=log)
                for i, r in done.items():
                    active[i].adopt_auto(r)
        for s in active:
            s.finish_turn()
            ftraj.write(json.dumps(s.log[-1], ensure_ascii=False) + "\n")
        ftraj.flush()
        best = [s.total(s.best_ev) for s in active if s.best_ev]
        log(f"[step {step}] {len(active)} phiên, {len(items)} chương trình chấm; "
            f"best TB {sum(best) / max(len(best), 1):.3f}")
        active = [s for s in active if not s.done]
        step += 1
    if auto_cfg is not None and fit_rewarder is not None and auto_cfg.polish:
        jobs = {}
        for i, s in enumerate(sessions):
            g = s.polish_job(auto_cfg)
            if g is not None:
                jobs[i] = (g, s.task)
        if jobs:
            done = drive(jobs, {"full": lambda it, tag: evaluate(rewarder, it, f"p{tag}"),
                                "fit": lambda it, tag: evaluate_fit(fit_rewarder, it, f"p{tag}")}, log=log)
            for i, r in done.items():
                sessions[i].adopt_polish(r)
                ftraj.write(json.dumps(sessions[i].log[-1], ensure_ascii=False) + "\n")
            best = [s.total(s.best_ev) for s in sessions if s.best_ev]
            log(f"[polish] best TB {sum(best) / max(len(best), 1):.3f}")
    ftraj.close()
    with open(os.path.join(out_dir, "best.jsonl"), "a", encoding="utf-8") as f:
        for s in sessions:
            f.write(json.dumps(s.result(), ensure_ascii=False) + "\n")
    for s in sessions:
        try:
            contact_sheet(s, os.path.join(out_dir, "sheets", f"{_safe(s.id)}.png"))
        except Exception as e:  # tấm xem nhanh hỏng không làm hỏng kết quả
            log(f"sheet {s.id}: {type(e).__name__}: {e}")


def _safe(x):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(x))[:80]


def contact_sheet(s: Session, path: str, h: int = 192):
    """Mỗi lượt một hàng: ảnh ref đầu tiên (hoặc text card) | render 45° | overlay (nếu có) | nhãn lượt."""
    rows = []
    font = _font(14)
    ref_imgs = list(s.task.get("images") or [])
    if ref_imgs:
        ref = load_images(ref_imgs[:1], h, bg=BG)[0]
    else:
        ref = Image.new("RGB", (h, h), (242, 244, 247))
        dr0 = ImageDraw.Draw(ref)
        pr = str(s.task.get("prompt") or s.id)
        dr0.text((8, 10), f"{str(s.id)[:22]}", fill=(30, 30, 30), font=font)
        for idx, start in enumerate(range(0, min(len(pr), 110), 22)):
            dr0.text((8, 36 + idx * 20), pr[start:start + 22], fill=(70, 70, 80), font=font)
    for rec in s.log:
        auto = rec.get("auto") or {}
        od = auto.get("out_dir") if auto.get("accepted") else rec.get("out_dir")
        cells = [ref]
        if od and os.path.exists(os.path.join(od, "color_045.png")):
            cells += load_images([os.path.join(od, "color_045.png")], h, bg=BG)
            ov = os.path.join(od, "overlay.png")
            if os.path.exists(ov):
                cells.append(Image.open(ov).convert("RGB").resize((h, h)))
        row = Image.new("RGB", (3 * h + 360, h), (250, 250, 250))
        for i, c in enumerate(cells):
            row.paste(c, (i * h, 0))
        dr = ImageDraw.Draw(row)
        tot = rec.get("total")
        if rec.get("stage") == "polish":
            res_line, acc = f"final polish from {tot:.3f}", "" if auto.get("accepted") else "no gain"
        elif rec.get("done") and not rec.get("changes"):
            res_line, acc = "done", ""
        elif rec.get("revert") and not rec.get("changes"):
            res_line, acc = "revert to best", ""
        else:
            res_line = (f"LLM {tot:.3f}" if isinstance(tot, (int, float)) and tot > -1
                        else f"error {str(rec.get('error'))[:40]}")
            acc = "accepted" if rec.get("accepted") else "not applied"
        if auto.get("accepted"):
            acc += f" | auto {auto['total']:.3f}"
        lines = [f"turn {rec['turn'] + 1} [{rec['stage']}]",
                 ", ".join(f"{k} {n}" for k, n in rec.get("changes", [])) or "-", res_line, acc]
        for j, ln in enumerate(lines):
            dr.text((3 * h + 10, 10 + 22 * j), ln[:48], fill=(20, 20, 20), font=font)
        rows.append(row)
    if not rows:
        return
    sheet = Image.new("RGB", (rows[0].width, sum(r.height + 4 for r in rows)), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 4
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sheet.save(path)


def fit_config(rc):
    """Điểm rẻ cho bước khớp số: chỉ bóng đổ + hình học 3D (+ phạt), không DINO, không cạnh."""
    from dataclasses import replace
    return replace(rc, use_sem=False, w_edge=0.0, w_sem=0.0)


def parse_stages(s: str) -> tuple:
    out = []
    for part in s.split(","):
        name, _, n = part.partition(":")
        out.append((name.strip(), int(n or 3)))
    return tuple(out)


def main():
    from env.pool import HarnessPool
    from env.reward import RewardConfig
    from algo.rewarder import Rewarder
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--blender", default=None, help="bỏ qua (lõi Forma không cần Blender)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["api", "hf", "oracle"], default="api")
    ap.add_argument("--api", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--adapter", default="", help="thư mục LoRA adapter (cho --policy hf)")
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--max-crops", type=int, default=DEFAULT_MAX_CROPS)
    ap.add_argument("--batch-gen", type=int, default=4, help="batch size sinh mỗi lượt cho --policy hf")
    ap.add_argument("--ref-bg", default="", help="nền ảnh ref (vd white/grey/texture; rỗng = nền xám mặc định)")
    ap.add_argument("--dtype", default="bfloat16", help="kiểu trọng số: auto|bfloat16|float16")
    ap.add_argument("--pipe-2gpu", action="store_true", help="chia Molmo3 qua 2 GPU bằng TwoStageMolmo3 (cho 2x T4)")
    ap.add_argument("--pipe-split", type=int, default=18, help="vị trí chia layer cho --pipe-2gpu")
    ap.add_argument("--api-key-env", default="", help="tên biến môi trường chứa API key")
    ap.add_argument("--oracle", default="", help="jsonl {id, code} chương trình đáp án (cho --policy oracle)")
    ap.add_argument("--init-from", default="", help="jsonl {id, code}: chương trình lượt đầu thay cho model")
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--mode", choices=["full", "one_part"], default="full",
                    help="chế độ phiên: full (viết cả bài) | one_part (mỗi lượt một bộ phận)")
    ap.add_argument("--obs-mode", choices=["legacy", "clean"], default="legacy",
                    help="quan sát: legacy (có overlay/điểm GT) | clean (chỉ render + Hullyeah audit + bbox)")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--stages", default="shape:8")
    ap.add_argument("--no-auto", action="store_true", help="tắt bước tự động (khớp số/màu, giảm tam giác)")
    ap.add_argument("--fit-evals", type=int, default=24, help="số lần chấm rẻ tối đa mỗi bộ phận")
    ap.add_argument("--fit-parts", type=int, default=3)
    ap.add_argument("--fit-res", type=int, default=128)
    ap.add_argument("--no-polish", action="store_true", help="bỏ bước đánh bóng mọi bộ phận cuối phiên")
    ap.add_argument("--polish-evals", type=int, default=32)
    ap.add_argument("--perturb", type=float, default=0.0, help="oracle: làm lệch hằng số ±tỉ lệ này")
    ap.add_argument("--plateau", type=int, default=3)
    ap.add_argument("--accept", choices=["always", "improve"], default="always")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-sem", action="store_true", help="bỏ DINO (nhanh hơn, không cần tải model)")
    ap.add_argument("--rot-invariant", action="store_true", help="mục tiêu từ mesh không có hướng chuẩn")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-maps", action="store_true", help="không render normal/depth map (tắt thành phần nrm)")
    ap.add_argument("--obs-maps", action="store_true", help="đưa ảnh lỗi pháp tuyến (nerr.png) vào quan sát")
    a = ap.parse_args()

    tasks = []
    for p in a.tasks:
        tasks += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    tasks = tasks[: a.limit or None]
    cfg = SessionConfig(max_turns=a.turns, stages=parse_stages(a.stages), plateau=a.plateau, accept=a.accept,
                        mode=a.mode, obs_mode=a.obs_mode, obs_maps=a.obs_maps)
    sessions = [Session(t, cfg) for t in tasks]
    sys_prompt_path = a.system_prompt or (os.path.join(HERE, "prompts", "system_clean.txt") if a.obs_mode == "clean" else None)
    load = lambda p: {str(r["id"]): r["code"] for r in map(json.loads, open(p, encoding="utf-8")) if r}  # noqa: E731
    init = load(a.init_from) if a.init_from else {}
    if a.policy == "oracle":
        policy = OraclePolicy(load(a.oracle), perturb=a.perturb)
    elif a.policy == "hf":
        policy = HFPolicy(
            a.model or DEFAULT_MODEL,
            system_text(sys_prompt_path),
            adapter=a.adapter,
            img_size=a.img_size,
            max_crops=a.max_crops,
            batch_size=a.batch_gen,
            temperature=a.temperature,
            max_tokens=a.max_tokens,
            dtype=a.dtype,
            ref_bg=a.ref_bg,
            pipe_2gpu=a.pipe_2gpu,
            pipe_split=a.pipe_split,
        )
    else:
        key = os.environ.get(a.api_key_env, "EMPTY") if a.api_key_env else "EMPTY"
        policy = OpenAIClient(a.api, a.model, key, a.temperature, a.max_tokens)
        policy = ApiPolicy(policy, system_text(sys_prompt_path), img_size=a.img_size)
    rc = RewardConfig(use_sem=not a.no_sem, rot_invariant=a.rot_invariant, mirror_invariant=a.rot_invariant)
    work = os.path.join(a.out, "render")
    with HarnessPool(workers=a.workers, work_dir=work) as pool:
        rw = Rewarder(pool, rc, work, device=a.device, res=a.res, samples=a.samples, maps=not a.no_maps)
        fit_rw = Rewarder(pool, fit_config(rc), work, res=a.fit_res, samples=1, shading="grey", maps=not a.no_maps)
        auto = None if a.no_auto else AutoConfig(fit_evals=a.fit_evals, fit_parts=a.fit_parts,
                                                 polish=not a.no_polish, polish_evals=a.polish_evals)
        run_sessions(sessions, policy, rw, a.out, init, a.concurrency, auto_cfg=auto, fit_rewarder=fit_rw)
    for s in sessions:
        print(f"{s.id}: best {s.total(s.best_ev)} at turn {s.best_turn + 1}/{s.turn}")


if __name__ == "__main__":
    main()
