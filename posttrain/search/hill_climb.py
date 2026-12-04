"""Tìm kiếm chương trình có phản hồi render (Hill Sampling 2609.25510 / CADEvolve 2602.16317 / EFT 2606.29082).

Mô hình đề xuất (teacher hoặc chính student) phục vụ qua endpoint OpenAI-compatible (vd `vllm serve Qwen/Qwen3.8-27B`).
Mỗi task: khởi tạo quần thể bằng K mẫu zero-shot → lặp: chọn cha (tournament trong top-k) → gửi ảnh ref + ảnh render của
cha + điểm từng thành phần + lỗi → xin chương trình sửa toàn bộ → render/chấm → nhận vào quần thể.

Đầu ra (<out>/):
  best.jsonl   {"id","code","reward",...}            → dữ liệu SFT/EFT (distill chương trình tốt nhất vào student)
  edits.jsonl  {"id","parent","child","r_parent","r_child","feedback"} → cặp sửa lỗi (KTO/DPO, hoặc SFT "sửa theo render")

python search/hill_climb.py --api http://localhost:8000/v1 --model Qwen/Qwen3.8-27B --tasks data/targets/tasks.jsonl \
    --system-prompt sft/prompts/image_to_forma_system_prompt.txt --out runs/hc1 --with-lib --init 8 --iters 6 --children 4
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from algo.prompting import build_user_prompt, clean_code, load_images, system_prompt  # noqa: E402
from algo.rewarder import Rewarder  # noqa: E402
from env.pool import HarnessPool  # noqa: E402
from env.reward import RewardConfig  # noqa: E402

FEEDBACK = """Your previous program (below) was executed and rendered from the same 4 camera angles as the reference.
The first {n_ref} images are the REFERENCE; the next {n_cand} images are the RENDER of your program.

Scores (1.0 = perfect): total={total:.3f} | silhouette IoU={iou} | semantic={sem} | edge/detail={edge} | 3D chamfer={cd}
Triangles={tris} (budget 20000), disconnected islands={islands}.
{error}
Study the differences (proportions, missing or extra parts, pose, silhouette, surface detail, colors) and write an
improved COMPLETE program. Output only the full Python script.

```python
{code}
```"""


def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


class Client:
    def __init__(self, api, model, key="EMPTY", temperature=0.8, max_tokens=8192, timeout=900):
        self.api, self.model, self.key = api.rstrip("/"), model, key
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout

    def chat(self, messages, n=1):
        body = {"model": self.model, "messages": messages, "n": n, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.api + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
                return [c["message"]["content"] or "" for c in out["choices"]]
            except Exception as e:  # mạng/quá tải → thử lại
                if attempt == 2:
                    print("API lỗi:", e)
                    return [""] * n
                time.sleep(5 * (attempt + 1))


def base_messages(sys_text, task, ref_imgs):
    names = [os.path.basename(p) for p in task["images"]]
    content = [{"type": "image_url", "image_url": {"url": _b64(im)}} for im in ref_imgs]
    content.append({"type": "text", "text": build_user_prompt(names, "forma")})
    return [{"role": "system", "content": sys_text}, {"role": "user", "content": content}]


def feedback_messages(sys_text, task, ref_imgs, parent, render_imgs):
    msgs = base_messages(sys_text, task, ref_imgs)
    s = parent["score"]
    err = ""
    if s.get("error"):
        err = f"ERROR: {s['error']}\n{(s.get('traceback') or '')[-600:]}\n"
    text = FEEDBACK.format(n_ref=len(ref_imgs), n_cand=len(render_imgs), total=s["total"], iou=_fmt(s.get("iou")),
                           sem=_fmt(s.get("sem")), edge=_fmt(s.get("edge")), cd=_fmt(s.get("cd_sim")),
                           tris=s.get("tris"), islands=s.get("n_islands"), error=err, code=parent["code"])
    msgs.append({"role": "assistant", "content": "```python\n" + parent["code"] + "```"})
    msgs.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": _b64(im)}}
                                             for im in render_imgs] + [{"type": "text", "text": text}]})
    return msgs


def run_task(task, a, client, rewarder, sys_text, rng, out_best, out_edits):
    ref = load_images(task["images"])
    pop = []

    def evaluate(codes, tag):
        sc = rewarder.score([(task, c) for c in codes], tag=f"{task['id']}_{tag}", keep=set(range(len(codes))))
        return [{"code": c, "score": s} for c, s in zip(codes, sc)]

    init = [clean_code(t) for t in client.chat(base_messages(sys_text, task, ref), n=a.init)]
    pop += evaluate(init, "init")
    for it in range(a.iters):
        pop.sort(key=lambda x: -x["score"]["total"])
        best = pop[0]["score"]["total"]
        print(f"[{task['id']}] iter {it} best={best:.3f} pop={len(pop)}", flush=True)
        if best >= a.stop_at:
            break
        top = pop[:a.topk]
        parents = [max(rng.sample(top, min(2, len(top))), key=lambda x: x["score"]["total"]) for _ in range(a.children)]
        msgs = []
        for p in parents:
            od = p["score"].get("out_dir")
            rimgs = load_images(Rewarder.view_paths(od)) if od and os.path.isdir(od) else []
            msgs.append(feedback_messages(sys_text, task, ref, p, rimgs))
        with ThreadPoolExecutor(a.concurrency) as ex:
            outs = list(ex.map(lambda m: client.chat(m, n=1)[0], msgs))
        kids = evaluate([clean_code(o) for o in outs], f"it{it}")
        for p, k in zip(parents, kids):
            out_edits.write(json.dumps({"id": task["id"], "parent": p["code"], "child": k["code"],
                                        "r_parent": p["score"]["total"], "r_child": k["score"]["total"],
                                        "parent_error": p["score"].get("error")}, ensure_ascii=False) + "\n")
        out_edits.flush()
        pop += kids
    pop.sort(key=lambda x: -x["score"]["total"])
    b = pop[0]
    out_best.write(json.dumps({"id": task["id"], "code": b["code"], "reward": b["score"]["total"],
                               "iou": b["score"].get("iou"), "with_lib": task.get("with_lib"),
                               "images": task["images"], "license": task.get("meta", {}).get("license")},
                              ensure_ascii=False) + "\n")
    out_best.flush()
    return b["score"]["total"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="", help="tên biến môi trường chứa API key (không truyền key trực tiếp)")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--system-prompt", required=True)
    ap.add_argument("--blender", default=None, help="bỏ qua (lõi Forma không cần Blender)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-lib", action="store_true")
    ap.add_argument("--init", type=int, default=8)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--children", type=int, default=4)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--stop-at", type=float, default=0.9)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = open(a.system_prompt, encoding="utf-8").read()
    tasks = []
    for p in a.tasks:
        tasks += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    done = set()
    bp = os.path.join(a.out, "best.jsonl")
    if os.path.exists(bp):
        done = {json.loads(l)["id"] for l in open(bp, encoding="utf-8") if l.strip()}
    tasks = [t for t in tasks if t["id"] not in done][: a.limit or None]
    client = Client(a.api, a.model, os.environ.get(a.api_key_env, "EMPTY") if a.api_key_env else "EMPTY",
                    a.temperature, a.max_tokens)
    rng = random.Random(a.seed)
    with HarnessPool(workers=a.workers, work_dir=os.path.join(a.out, "render")) as pool, \
            open(bp, "a", encoding="utf-8") as fb, open(os.path.join(a.out, "edits.jsonl"), "a", encoding="utf-8") as fe:
        rw = Rewarder(pool, RewardConfig(), os.path.join(a.out, "render"), res=a.res)
        for t in tasks:
            t.setdefault("with_lib", a.with_lib)
            r = run_task(t, a, client, rw, system_prompt(base, t["with_lib"]), rng, fb, fe)
            print(f"[{t['id']}] xong best={r:.3f}", flush=True)


if __name__ == "__main__":
    main()
