"""Post-training một GPU cho student VLM viết code bpy: RL theo verifier (render) + on-policy distillation từ teacher.

Lịch huấn luyện = chuỗi pha (Sequential Beats Joint 2609.04108: OPD trước, RL sau; Overshoot 2610.25034: dừng sớm):
  --phases "opd:150,rl:400"        OPD thuần 150 bước rồi RL 400 bước
  --phases "vopd:200,rl:300"       VOPD (2611.30325): OPD có trọng số theo độ đồng thuận teacher–verifier
  --phases "mix:300"               advantage = w_rl·A_verifier + w_opd·A_teacher (--mix-opd-weight)

Mô hình: base (bf16) + merge adapter SFT → thêm LoRA RL mới; π_ref = tắt LoRA RL (chính là model SFT).
Sinh mẫu: --backend hf (đơn giản, chậm) hoặc vllm (nhanh; base đã merge lưu đĩa + LoRA nạp nóng mỗi bước).
Loss: --loss cispo|gspo|dapo|drgrpo|grpo; advantage nhóm --adv drgrpo|grpo|rloo; lọc nhóm zero-variance.
Chọn task: hard-example mining — ưu tiên task có phương sai reward cao (đang học được), giảm task đã giải/vô vọng.

Ví dụ (A100 80GB):
  python train_rl.py --model allenai/Molmo3-4B --sft-adapter /ckpt/sft_replay --tasks data/targets/tasks.jsonl \
      --out runs/rl1 --backend hf --with-lib --phases rl:400 --group 8 --prompts 4
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import random
import re
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from algo.losses import (LossConfig, group_advantages, opd_advantage, policy_loss,  # noqa: E402
                         token_logprobs, vopd_coef)
from algo.prompting import (clean_code, configure_vision_processor, load_images, make_msgs,  # noqa: E402
                            render_template, system_prompt)
from algo.rewarder import Rewarder  # noqa: E402
from env.pool import HarnessPool  # noqa: E402
from env.reward import RewardConfig  # noqa: E402
from algo.code_style import summarize_styles  # noqa: E402
from models.molmo3 import (  # noqa: E402
    DEFAULT_MAX_CROPS,
    DEFAULT_MODEL,
    is_molmo3,
    load_vlm,
    lora_target_regex as _shared_lora_target_regex,
    prepare_processor_inputs,
    save_molmo3_processor,
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ task sampling
class TaskSampler:
    """Hard-example mining: trọng số ∝ eps + std_ema (task đang có tín hiệu học) · (1 − solved); task chưa thử ưu tiên."""

    def __init__(self, tasks, seed=0, eps=0.05, solved_thr=0.9, ema=0.5):
        self.tasks, self.rng = tasks, random.Random(seed)
        self.stats = {t["id"]: {"n": 0, "mean": 0.0, "std": 0.5} for t in tasks}
        self.eps, self.solved_thr, self.ema = eps, solved_thr, ema

    def sample(self, k):
        w = []
        for t in self.tasks:
            s = self.stats[t["id"]]
            if s["n"] == 0:
                w.append(1.0)
            else:
                w.append((self.eps + s["std"]) * (0.1 if s["mean"] > self.solved_thr else 1.0))
        idx = set()
        while len(idx) < min(k, len(self.tasks)):
            idx.add(self.rng.choices(range(len(self.tasks)), weights=w)[0])
        return [self.tasks[i] for i in idx]

    def update(self, tid, rewards):
        s, r = self.stats[tid], np.asarray(rewards, dtype=float)
        a = 1.0 if s["n"] == 0 else self.ema
        s["mean"] = (1 - a) * s["mean"] + a * float(r.mean())
        s["std"] = (1 - a) * s["std"] + a * float(r.std())
        s["n"] += 1

    def state(self):
        return self.stats

    def load(self, st):
        self.stats.update({k: v for k, v in st.items() if k in self.stats})


def load_tasks(paths, with_lib_default):
    tasks = []
    for p in paths:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                t = json.loads(l)
                t.setdefault("with_lib", with_lib_default)
                tasks.append(t)
    return tasks


def parse_phases(spec):
    out = []
    for part in spec.split(","):
        kind, n = part.split(":")
        assert kind in ("rl", "opd", "vopd", "mix"), kind
        out.append((kind, int(n)))
    return out


# ------------------------------------------------------------------------------------------------ model
def lora_target_regex(model):
    """Mọi nn.Linear của phần ngôn ngữ (bỏ vit/vision tower/connector/grounding/lm_head)."""
    return _shared_lora_target_regex(model, include_projector=False)


def load_policy(a):
    from peft import LoraConfig, PeftModel, get_peft_model

    model, processor = load_vlm(
        a.model,
        dtype=a.dtype,
        attn_implementation=a.attn,
        adapter_path=a.sft_adapter,
        merge_adapter=bool(a.sft_adapter),
        patch_for_train=True,
        omit_logits_when_labels=False,
        img_tokens=a.img_tokens,
        max_crops=a.max_crops,
    )
    model.to(a.device)
    merged_dir = None
    if a.backend == "vllm":
        merged_dir = os.path.join(a.out, "merged_sft")
        if not os.path.exists(os.path.join(merged_dir, "config.json")):
            log("lưu base đã merge cho vLLM →", merged_dir)
            model.save_pretrained(merged_dir, safe_serialization=True)
            save_molmo3_processor(processor, merged_dir)
    if a.resume and os.path.exists(os.path.join(a.out, "adapter_last", "adapter_config.json")):
        model = PeftModel.from_pretrained(model, os.path.join(a.out, "adapter_last"), is_trainable=True)
    else:
        cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, use_rslora=True,
                         target_modules=lora_target_regex(model), task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, processor, merged_dir


class Teacher:
    """Teacher chỉ forward để lấy logprob của completion do student sinh (cùng tokenizer bắt buộc)."""

    def __init__(self, a, student_tok):
        self.model, self.processor = load_vlm(
            a.teacher,
            dtype=a.dtype,
            attn_implementation=a.attn,
            device_map={"": a.device} if a.teacher_4bit else None,
            quant_4bit=a.teacher_4bit,
            patch_for_train=True,
            omit_logits_when_labels=False,
            img_tokens=a.img_tokens,
            max_crops=a.max_crops,
        )
        self.model.eval()
        tt = self.processor.tokenizer
        probe = "# @part body\nbody = box(1, 2, 0.5, at=(0, 0, 0.25)) | bevel(sharp, 0.05) | color(0.9, 0.2, 0.1)  # ✓ 日本\n"
        if tt(probe)["input_ids"] != student_tok(probe)["input_ids"] or len(tt) != len(student_tok):
            raise SystemExit("teacher và student khác tokenizer → OPD theo token không hợp lệ")
        if not a.teacher_4bit:
            self.model.to(a.device)
        self.sys_extra = a.teacher_hint

    @torch.no_grad()
    def logprobs(self, task, imgs, comp_ids, comp_mask, a):
        msgs = make_msgs(system_prompt(a.sys_base, False) + self.sys_extra,
                         [os.path.basename(p) for p in task["images"]], len(imgs))
        text = render_template(self.processor, msgs, True)
        return seq_logprobs(self.model, self.processor, text, imgs, comp_ids, comp_mask, a, grad=False)


def seq_logprobs(model, processor, prompt_text, imgs, comp_ids, comp_mask, a, grad=True):
    """logp [B,T] của completion (B mẫu cùng prompt). Chỉ tính logits cho phần completion (logits_to_keep)."""
    B, T = comp_ids.shape
    enc = prepare_processor_inputs(processor, [prompt_text] * B, [imgs] * B if imgs else None, return_tensors="pt")
    enc = {k: v.to(a.device) for k, v in enc.items()}
    P = enc["input_ids"].shape[1]
    ids = torch.cat([enc["input_ids"], comp_ids], 1)
    att = torch.cat([enc["attention_mask"], comp_mask.long()], 1)
    for k, v in list(enc.items()):  # mm_token_type_ids / token_type_ids… cũng phải kéo dài theo completion
        if k not in ("input_ids", "attention_mask") and v.dim() == 2 and v.shape == (B, P):
            enc[k] = torch.cat([v, torch.zeros((B, T), dtype=v.dtype, device=v.device)], 1)
    enc.update(input_ids=ids, attention_mask=att)
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    with ctx, torch.autocast("cuda", dtype=a.dtype, enabled=a.device.startswith("cuda")):
        out = model(**enc, logits_to_keep=T + 1, use_cache=False)
    logits = out.logits[:, :-1] if out.logits.shape[1] == T + 1 else out.logits[:, P - 1:P - 1 + T]
    return token_logprobs(logits, comp_ids, chunk=a.logit_chunk)


# ------------------------------------------------------------------------------------------------ rollout
class HFGen:
    def __init__(self, model, processor, a):
        self.model, self.processor, self.a = model, processor, a

    @torch.no_grad()
    def generate(self, prompt_text, imgs, n, temperature, step):
        a, tok = self.a, self.processor.tokenizer
        if n > 1 and is_molmo3(self.model):
            enc = prepare_processor_inputs(
                self.processor,
                [prompt_text] * n,
                [imgs] * n if imgs else None,
                return_tensors="pt",
            ).to(a.device)
            num_ret = 1
        else:
            enc = prepare_processor_inputs(
                self.processor,
                [prompt_text],
                [imgs] if imgs else None,
                return_tensors="pt",
            ).to(a.device)
            num_ret = n
        self.model.eval()
        kw = dict(max_new_tokens=a.max_new_tokens, do_sample=temperature > 0, num_return_sequences=num_ret,
                  pad_token_id=tok.pad_token_id or tok.eos_token_id, use_cache=True)
        if temperature > 0:
            kw.update(temperature=temperature, top_p=a.top_p)
        with torch.autocast("cuda", dtype=a.dtype, enabled=a.device.startswith("cuda")):
            out = self.model.generate(**enc, **kw)
        self.model.train()
        seqs = out.sequences if hasattr(out, "sequences") else out
        P = enc["input_ids"].shape[1]
        res = []
        eos = {tok.eos_token_id, tok.pad_token_id} - {None}
        for row in seqs[:, P:].tolist():
            ids = []
            for t in row:
                ids.append(t)
                if t in eos:
                    break
            trunc = ids[-1] not in eos
            res.append({"ids": ids, "behav_logp": None, "truncated": trunc})
        return res

    def sync(self, model, step):
        pass


class VLLMGen:
    """vLLM sinh mẫu với base đã merge SFT; LoRA RL lưu ra đĩa và nạp nóng mỗi bước (LoRARequest id mới)."""

    def __init__(self, merged_dir, a):
        from vllm import LLM
        self.a = a
        self.llm = LLM(model=merged_dir, enable_lora=True, max_lora_rank=a.lora_r, max_loras=1,
                       gpu_memory_utilization=a.vllm_mem, max_model_len=a.max_model_len, dtype="bfloat16",
                       limit_mm_per_prompt={"image": 8}, enable_prefix_caching=True, seed=a.seed,
                       mm_processor_kwargs=a.vllm_mm_kwargs or None)
        self.lora_dir, self.lora_id = None, 0

    def sync(self, model, step):
        d = os.path.join(self.a.out, f"adapter_live_{step % 2}")
        shutil.rmtree(d, ignore_errors=True)
        model.save_pretrained(d)
        self.lora_dir, self.lora_id = d, step + 1

    def generate(self, prompt_text, imgs, n, temperature, step):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        a = self.a
        sp = SamplingParams(n=n, temperature=max(temperature, 0.0), top_p=a.top_p if temperature > 0 else 1.0,
                            max_tokens=a.max_new_tokens, logprobs=0, seed=None)
        lr = LoRARequest(f"rl{self.lora_id}", self.lora_id, self.lora_dir) if self.lora_dir else None
        inp = {"prompt": prompt_text}
        if imgs:
            inp["multi_modal_data"] = {"image": imgs}
        outs = self.llm.generate([inp], sp, lora_request=lr, use_tqdm=False)[0].outputs
        res = []
        for o in outs:
            lp = None
            if o.logprobs:
                lp = [d[t].logprob if t in d else float("nan") for t, d in zip(o.token_ids, o.logprobs)]
            res.append({"ids": list(o.token_ids), "behav_logp": lp, "truncated": o.finish_reason == "length"})
        return res


def pad(seqs, pad_id, device, dtype=torch.long, value=None):
    T = max(1, max(len(s) for s in seqs))
    x = torch.full((len(seqs), T), pad_id if value is None else value, dtype=dtype)
    m = torch.zeros((len(seqs), T), dtype=torch.float32)
    for i, s in enumerate(seqs):
        if s:
            x[i, :len(s)] = torch.tensor(s, dtype=dtype)
            m[i, :len(s)] = 1
    return x.to(device), m.to(device)


# ------------------------------------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sft-adapter", default="")
    ap.add_argument("--system-prompt", required=True, help="sft/prompts/image_to_forma_system_prompt.txt (cùng bản dùng lúc SFT)")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--eval-tasks", nargs="*", default=[])
    ap.add_argument("--blender", default=None, help="bỏ qua (lõi Forma không cần Blender)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-lib", action="store_true", help="mặc định cho task không ghi with_lib")
    ap.add_argument("--phases", default="rl:300")
    ap.add_argument("--mix-opd-weight", type=float, default=0.5)
    ap.add_argument("--vopd-lambda", type=float, default=1.0)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--teacher-4bit", action="store_true")
    ap.add_argument("--teacher-hint", default="", help="đoạn thêm vào system prompt của teacher (privileged info)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--vllm-mem", type=float, default=0.3)
    ap.add_argument("--vllm-mm-kwargs", type=json.loads, default=None)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=4, help="số task mỗi bước")
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--loss", default="cispo")
    ap.add_argument("--adv", default="drgrpo")
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--tis-cap", type=float, default=2.0)
    ap.add_argument("--overlong-penalty", type=float, default=0.1, help="trừ thêm khi completion bị cắt cụt")
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--micro-bsz", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--img-tokens", type=int, default=280)
    ap.add_argument("--max-crops", type=int, default=DEFAULT_MAX_CROPS)
    ap.add_argument("--logit-chunk", type=int, default=1024)
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--render-res", type=int, default=256)
    ap.add_argument("--render-samples", type=int, default=8)
    ap.add_argument("--rot-invariant", action="store_true")
    ap.add_argument("--mirror-invariant", action="store_true")
    ap.add_argument("--no-sem", action="store_true")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a.dtype = getattr(torch, a.dtype)
    a.sys_base = open(a.system_prompt, encoding="utf-8").read()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    json.dump({k: (str(v) if k == "dtype" else v) for k, v in vars(a).items() if k != "sys_base"},
              open(os.path.join(a.out, "args.json"), "w"), indent=1)

    phases = parse_phases(a.phases)
    if any(k in ("opd", "vopd", "mix") for k, _ in phases) and not a.teacher:
        raise SystemExit("pha opd/vopd/mix cần --teacher")
    tasks = load_tasks(a.tasks, a.with_lib)
    eval_tasks = load_tasks(a.eval_tasks, a.with_lib) if a.eval_tasks else []
    log(f"{len(tasks)} task train, {len(eval_tasks)} task eval, phases={phases}")

    model, processor, merged_dir = load_policy(a)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    teacher = Teacher(a, tok) if a.teacher else None
    gen = VLLMGen(merged_dir, a) if a.backend == "vllm" else HFGen(model, processor, a)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.99),
                            weight_decay=0.0)
    lcfg = LossConfig(kind=a.loss, kl_coef=a.kl_coef, tis_cap=a.tis_cap, max_len=a.max_new_tokens)
    rcfg = RewardConfig(rot_invariant=a.rot_invariant, mirror_invariant=a.mirror_invariant, use_sem=not a.no_sem)
    sampler = TaskSampler(tasks, a.seed)
    step0 = 0
    st_path = os.path.join(a.out, "trainer_state.pt")
    if a.resume and os.path.exists(st_path):
        st = torch.load(st_path, weights_only=False)
        opt.load_state_dict(st["opt"]), sampler.load(st["sampler"])
        step0 = st["step"]
        log("resume từ bước", step0)
    metrics_f = open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8")
    samples_f = open(os.path.join(a.out, "samples.jsonl"), "a", encoding="utf-8")

    pool = HarnessPool(workers=a.workers, work_dir=os.path.join(a.out, "render"),
                       default_timeout=90)
    rewarder = Rewarder(pool, rcfg, os.path.join(a.out, "render"), device=a.device, res=a.render_res,
                        samples=a.render_samples)

    def prompt_for(task):
        imgs = load_images(task["images"])
        msgs = make_msgs(system_prompt(a.sys_base, False), [os.path.basename(p) for p in task["images"]],
                         len(imgs))
        return render_template(processor, msgs, True), imgs

    def evaluate(step):
        if not eval_tasks:
            return
        items = []
        for t in eval_tasks:
            text, imgs = prompt_for(t)
            o = gen.generate(text, imgs, 1, 0.0, step)[0]
            items.append((t, clean_code(tok.decode(o["ids"], skip_special_tokens=True))))
        sc = rewarder.score(items, tag=f"ev{step}")
        r = [s["total"] for s in sc]
        m = {"step": step, "eval_reward": float(np.mean(r)), "eval_exec": float(np.mean([s["ok"] for s in sc])),
             "eval_iou": float(np.mean([s.get("iou", 0) or 0 for s in sc]))}
        # lưới an toàn chống thiên vị thư viện: điểm tách theo nhóm task (with_lib) + kiểu code model viết
        for flag, tag in ((False, "plain"), (True, "lib")):
            idx = [i for i, (t, _) in enumerate(items) if bool(t.get("with_lib")) == flag]
            if idx:
                m[f"eval_reward_{tag}"] = float(np.mean([r[i] for i in idx]))
                m[f"eval_exec_{tag}"] = float(np.mean([sc[i]["ok"] for i in idx]))
                st = summarize_styles([items[i][1] for i in idx])
                m[f"eval_{tag}_lib_rate"], m[f"eval_{tag}_plain_rate"] = st["lib_rate"], st["plain_rate"]
        log("EVAL", m)
        metrics_f.write(json.dumps(m) + "\n"), metrics_f.flush()

    # vị trí bước → pha
    bounds, acc = [], 0
    for k, n in phases:
        acc += n
        bounds.append((acc, k))
    total_steps = acc
    gen.sync(model, step0)
    if step0 == 0:
        evaluate(0)

    for step in range(step0, total_steps):
        phase = next(k for b, k in bounds if step < b)
        t0 = time.time()
        batch = sampler.sample(a.prompts)
        groups = []
        for task in batch:
            text, imgs = prompt_for(task)
            outs = gen.generate(text, imgs, a.group, a.temperature, step)
            codes = [clean_code(tok.decode(o["ids"], skip_special_tokens=True)) for o in outs]
            groups.append({"task": task, "text": text, "imgs": imgs, "outs": outs, "codes": codes})
        t_gen = time.time() - t0

        items = [(g["task"], c) for g in groups for c in g["codes"]]
        scores = rewarder.score(items, tag=f"s{step}")
        t_rew = time.time() - t0 - t_gen
        rewards = torch.tensor([s["total"] for s in scores], dtype=torch.float32)
        trunc = torch.tensor([o["truncated"] for g in groups for o in g["outs"]], dtype=torch.bool)
        rewards_shaped = rewards - a.overlong_penalty * trunc.float()
        adv_seq, keep_mask = group_advantages(rewards_shaped, a.group, a.adv)
        for gi, g in enumerate(groups):
            sampler.update(g["task"]["id"], rewards[gi * a.group:(gi + 1) * a.group].tolist())

        # ---- cập nhật: duyệt từng nhóm, micro-batch trong nhóm; 1 bước optimizer / bước (on-policy, ratio = 1)
        model.train()
        opt.zero_grad(set_to_none=True)
        n_tok_total = sum(len(o["ids"]) for g in groups for o in g["outs"])
        use_seq = phase in ("rl", "mix")
        stats_acc, n_used, c_vals = [], 0, []
        for gi, g in enumerate(groups):
            sl = slice(gi * a.group, (gi + 1) * a.group)
            if use_seq and phase == "rl" and not keep_mask[sl].any():
                continue  # zero-variance: không có tín hiệu
            ids_all, m_all = pad([o["ids"] for o in g["outs"]], pad_id, a.device)
            behav = None
            if g["outs"][0]["behav_logp"] is not None:
                behav, _ = pad([o["behav_logp"] for o in g["outs"]], 0, a.device, torch.float32, 0.0)
                behav = torch.nan_to_num(behav, nan=0.0)
            t_lp = ref_lp = None
            if phase != "rl":
                t_lp = torch.cat([teacher.logprobs(g["task"], g["imgs"], ids_all[i:i + a.micro_bsz],
                                                   m_all[i:i + a.micro_bsz], a)
                                  for i in range(0, a.group, a.micro_bsz)])
            if phase == "vopd" or a.kl_coef > 0:
                with model.disable_adapter():
                    ref_lp = torch.cat([seq_logprobs(model, processor, g["text"], g["imgs"], ids_all[i:i + a.micro_bsz],
                                                     m_all[i:i + a.micro_bsz], a, grad=False)
                                        for i in range(0, a.group, a.micro_bsz)])
            vc = None
            if phase == "vopd":  # c_x chỉ phụ thuộc teacher/ref/reward → tính một lần cho cả nhóm
                vc = vopd_coef(rewards[sl].to(a.device), t_lp, ref_lp, m_all, a.group)
                c_vals.append(float(vc[0]))
            for i in range(0, a.group, a.micro_bsz):
                ids, m = ids_all[i:i + a.micro_bsz], m_all[i:i + a.micro_bsz]
                lp = seq_logprobs(model, processor, g["text"], g["imgs"], ids, m, a, grad=True)
                old = lp.detach()  # on-policy, 1 bước optimizer / batch → ratio = 1 (lệch vLLM xử lý bằng TIS)
                mb = slice(i, i + a.micro_bsz)
                if phase == "rl":
                    adv = adv_seq[sl][mb].to(a.device)
                elif phase == "opd":
                    adv = opd_advantage(old, t_lp[mb], m)
                elif phase == "vopd":
                    adv = (opd_advantage(old, t_lp[mb], m)
                           + a.vopd_lambda * vc[mb, None] * ((t_lp[mb] - ref_lp[mb]).clamp(-10, 10) * m)).detach()
                else:  # mix
                    adv = (adv_seq[sl][mb].to(a.device)[:, None] * m
                           + a.mix_opd_weight * opd_advantage(old, t_lp[mb], m))
                loss, st = policy_loss(lp, old, adv, m, lcfg,
                                       ref_logp=None if ref_lp is None else ref_lp[i:i + a.micro_bsz],
                                       behav_logp=None if behav is None else behav[i:i + a.micro_bsz])
                # chuẩn hoá token-level toàn bước: policy_loss trả trung bình trên micro-batch → nhân tỉ lệ token
                w = float(m.sum()) / max(n_tok_total, 1)
                (loss * w).backward()
                stats_acc.append(st)
                n_used += ids.shape[0]
                del lp, loss
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], a.max_grad_norm)
        if n_used:
            opt.step()
        opt.zero_grad(set_to_none=True)
        gen.sync(model, step + 1)
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

        # ---- log
        comp = {k: float(np.mean([s.get(k) for s in scores if s.get(k) is not None] or [float("nan")]))
                for k in ("iou", "sem", "edge", "cd_sim")}
        m = {"step": step + 1, "phase": phase, "reward": float(rewards.mean()), "reward_max": float(rewards.max()),
             "reward_std": float(rewards.std()), "exec": float(np.mean([s["ok"] for s in scores])),
             "trunc": float(trunc.float().mean()), "tok_mean": n_tok_total / len(scores),
             "groups_used": int(sum(bool(keep_mask[gi * a.group:(gi + 1) * a.group].any())
                                    for gi in range(len(groups)))),
             "seq_used": n_used, "grad_norm": float(gn), "t_gen": t_gen, "t_reward": t_rew,
             "t_step": time.time() - t0, **comp}
        if stats_acc:
            for k in stats_acc[0]:
                m[k] = float(np.mean([s[k] for s in stats_acc if k in s]))
        if c_vals:
            m["vopd_c"] = float(np.mean(c_vals))
        log(json.dumps(m))
        metrics_f.write(json.dumps(m) + "\n"), metrics_f.flush()
        for gi, g in enumerate(groups):
            r = rewards[gi * a.group:(gi + 1) * a.group]
            b = int(r.argmax())
            samples_f.write(json.dumps({"step": step + 1, "task": g["task"]["id"], "best_reward": float(r[b]),
                                        "mean_reward": float(r.mean()), "code": g["codes"][b],
                                        "errors": [s.get("error") for s in scores[gi * a.group:(gi + 1) * a.group]]},
                                       ensure_ascii=False) + "\n")
        samples_f.flush()

        if (step + 1) % a.save_every == 0 or step + 1 == total_steps:
            d = os.path.join(a.out, "adapter_last")
            model.save_pretrained(d)
            torch.save({"opt": opt.state_dict(), "sampler": sampler.state(), "step": step + 1}, st_path)
            shutil.copytree(d, os.path.join(a.out, f"adapter_step{step + 1}"), dirs_exist_ok=True)
            log("lưu adapter", step + 1)
        if a.eval_every and (step + 1) % a.eval_every == 0:
            evaluate(step + 1)
        gc.collect()
    pool.close()
    log("xong")


if __name__ == "__main__":
    main()
