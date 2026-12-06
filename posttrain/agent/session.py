"""Một phiên "nhìn rồi sửa": trạng thái chương trình, giai đoạn, lịch sử, dựng quan sát cho model.

Vòng lặp (xem run.py):
    obs = s.observe()                          # ảnh + văn bản cho model
    code = s.prepare(model_output)             # áp lệnh sửa + sửa máy móc → mã cần chấm (None = không cần chấm)
    ev = evaluate(rewarder, [(s.task, code)])  # chấm theo lô, nhiều phiên dùng chung một HarnessPool
    s.commit(ev[0], finish=False)
    job = s.auto_job(auto_cfg)                 # bước tự động (auto.py): tam giác → khớp số → khớp màu
    s.adopt_auto(drive(...)[...])
    s.finish_turn()

Quy tắc trạng thái:
  - Lượt đầu: model viết cả chương trình, chia khối '# @part'. Các lượt sau chỉ gửi khối cần sửa.
  - Chương trình sửa bị lỗi → KHÔNG nhận (giữ bản chạy được gần nhất), báo lỗi kèm tên bộ phận.
  - accept="improve": chỉ nhận khi điểm không giảm quá tol (kiểu hill-climb); mặc định "always" nhận mọi bản chạy được.
  - Giai đoạn (SEIG): shape → color. Sang giai đoạn sau khi hết lượt của giai đoạn, khi chững lại `plateau` lượt,
    hoặc khi model gửi '# @done'. Kết quả cuối = chương trình điểm cao nhất.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .auto import AutoConfig, automate, repair
from .feedback import analyze, format_report
from .program import Program, apply_action, describe, parse_action

STAGE_TEXT = {
    "shape": "SHAPE - get the structure right: which parts exist, their kind of shape, rough size and placement, "
             "material kind. The harness tunes exact numbers and colors for you.",
    "color": "COLOR - the shape is mostly settled: fix each part's color/material (see the color table). "
             "Small shape fixes are still allowed.",
    "detail": "DETAIL - add the small parts the reference shows (trims, handles, eyes, panels) within the triangle "
              "budget; do not break what already matches.",
}

START = """Build the object shown in the reference images.
Images: {img_note}.
Write the COMPLETE Forma program now, split into parts: before each component put a line `# @part <name>` (body,
roof, wheels, handle, ...); one word per name, use underscores. A part's result is the last variable assigned in it;
the harness unions all parts into the model (do not write the final union yourself). Later turns will show you
renders of your program and you will fix it part by part, so make every component its own part.
Keep it short: no comments that restate the code, no helper code you do not use.
After every turn the harness automatically tunes the numbers of the parts you wrote and fits all colors against the
reference, so rough numbers are fine: spend your effort on the right parts, shapes and proportions."""

EDIT_RULES = """Reply with ONLY the parts you change. For each: a line `# @part <name>` followed by that part's complete
new code (it replaces the old code of that part; a new name adds a part at the end). `# @delete <name>` removes a part,
`# @revert` goes back to your best program, `# @done` ends this stage. Change one to three parts per turn.
Numbers and colors are tuned automatically after your turn: fix STRUCTURE (missing or wrong parts, wrong shape type,
wrong arrangement), not small offsets."""

# Chế độ "mỗi lượt một bộ phận" (dữ liệu replay, data/replay.py): lượt đầu chỉ viết bộ phận nền, mỗi lượt sau thêm
# đúng một bộ phận, hoặc sửa/xoá một bộ phận sai, hoặc kết thúc.
START_ONE = """Build the object shown in the reference images, ONE PART PER TURN.
Images: {img_note}.
This turn: write `# @part <name>` and the Forma code of the FIRST part only: the part the
rest is built from (main body, walls, trunk, base, or the bottom piece the others stack on). One word per name,
underscores allowed. In each later turn you will see renders of your program and add the next part.
Rough numbers are fine: after every turn the harness tunes the numbers of the part you wrote and fits colors."""

EDIT_ONE = """Reply with exactly ONE of:
- the next part: `# @part <new name>` + its code (added at the end); build big parts before small details;
- a fix: `# @part <existing name>` + that part's complete new code, when the renders show it is clearly wrong
  (wrong shape, size or place: red/blue areas around it);
- `# @delete <name>` to remove a part the reference does not have;
- `# @done` when every part of the reference is present.
Small offsets and colors are tuned automatically: fix only clear structural mistakes, then keep adding parts."""

START_CLEAN = """Build the 3D object described or shown below.
{img_note}{task_block}Write the COMPLETE Forma-Pipe program now, split into parts: before each component put a line `# @part <name>` (one word per name, underscores allowed). A part's result is the last variable assigned in it; all parts are unioned automatically.
Set realistic proportions, positions, overlaps, and colors directly. After this turn you will inspect 4 rendered views and a geometry self-audit of your mesh."""

START_ONE_CLEAN = """Build the 3D object described or shown below, ONE PART PER TURN.
{img_note}{task_block}This turn: write `# @part <name>` and the Forma-Pipe code of the FIRST part only: the main structural base or core piece the rest connects to (one word per name, underscores allowed).
Set realistic proportions, position, and color directly. In each later turn you will inspect 4 rendered views and a geometry self-audit of your program to fix issues or add the next part."""

EDIT_RULES_CLEAN = """Inspect your 4 rendered views, the geometry audit, and the per-part bounding boxes against the target task/image(s).
Reply with ONLY the parts you add or change (`# @part <name>` + its complete new code), `# @delete <name>`, `# @revert`, or `# @done` if complete and watertight. Fix proportions, floating parts, placements, colors, and missing details directly."""

EDIT_ONE_CLEAN = """Inspect your 4 rendered views, the geometry audit, and the per-part bounding boxes against the target task/image(s).
Reply with ONE of:
- add a new part: `# @part <new name>` + its complete code (attached cleanly to the body);
- fix an existing part: `# @part <existing name>` + its complete new code (fix shape, size, placement, gap/floating, or color);
- remove an extra part: `# @delete <name>`;
- finish: `# @done` when all major components and details match cleanly with no floating parts."""


def format_self_audit(res: dict | None, part_order: list[str] | None = None, tri_budget: int = 20000) -> list[str]:
    """Định dạng phản hồi tự kiểm hoàn toàn từ kết quả thực thi ứng viên (không dùng GT)."""
    res = res or {}
    L: list[str] = []
    tris = int(res.get("tris") or 0)
    wt = res.get("watertight")
    wt_s = "yes" if wt is True else ("no" if wt is False else "unknown")
    nislands = res.get("n_islands")
    isl_s = str(int(nislands)) if isinstance(nislands, (int, float)) else "unknown"
    parts = res.get("parts") or {}
    bbs = [v["bbox"] for v in parts.values() if isinstance(v, dict) and v.get("bbox")]
    bbox_s = ""
    if bbs:
        lo = [min(b[0][i] for b in bbs) for i in range(3)]
        hi = [max(b[1][i] for b in bbs) for i in range(3)]
        sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        bbox_s = (
            f" | bbox x[{lo[0]:.2f},{hi[0]:.2f}] y[{lo[1]:.2f},{hi[1]:.2f}] z[{lo[2]:.2f},{hi[2]:.2f}]"
            f" (size {sx:.2f}x{sy:.2f}x{sz:.2f}m)"
        )
    L.append(f"Geometry audit: triangles {tris:,}/{tri_budget:,} | watertight: {wt_s} | islands: {isl_s}{bbox_s}")
    if tris > tri_budget:
        L.append("Over the triangle budget: use fewer sides/segments or fewer copies.")
    nf = int(res.get("floating_parts") or 0)
    if nf > 0:
        big, tiny = int(res.get("floating_macro") or 0), int(res.get("floating_micro") or 0)
        kinds = ", ".join(x for x in (f"{big} large" if big else "", f"{tiny} tiny" if tiny else "") if x)
        kind_s = f" ({kinds})" if kinds else ""
        L.append(f"Floating pieces: {nf} piece(s){kind_s} do not touch the main body (penalized; make parts overlap slightly).")
    si = int(res.get("self_intersections") or 0)
    if si > 0:
        L.append(f"Self-intersections: {si} detected.")
    fw = list(dict.fromkeys(str(w) for w in ((res.get("forma") or {}).get("warnings") or [])
                            if "__model" not in str(w) and "t2a_model" not in str(w)))
    if fw:
        L.append("Forma warnings: " + "; ".join(fw[:6]))
    order = [n for n in (part_order or []) if n in parts] + [n for n in parts if n not in (part_order or [])]
    if order:
        L.append("Parts (bbox in meters | tris):")
        for name in order:
            info = parts.get(name) or {}
            bb = info.get("bbox")
            ptris = int(info.get("tris") or 0)
            if bb:
                lo, hi = bb[0], bb[1]
                L.append(
                    f"  {name}: x[{lo[0]:.3f},{hi[0]:.3f}] y[{lo[1]:.3f},{hi[1]:.3f}] "
                    f"z[{lo[2]:.3f},{hi[2]:.3f}] | {ptris} tris"
                )
            else:
                L.append(f"  {name}: {ptris} tris")
    return L


@dataclass
class SessionConfig:
    max_turns: int = 8
    stages: tuple = (("shape", 8),)
    plateau: int = 3              # số lượt liên tiếp không vượt best (≥ min_gain) → sang giai đoạn sau
    min_gain: float = 0.005
    accept: str = "always"        # "always" | "improve"
    tol: float = 0.0              # accept="improve": nhận nếu total ≥ hiện tại − tol
    history: int = 6
    tri_budget: int = 20000
    mode: str = "full"            # "full": lượt đầu viết cả chương trình | "one_part": mỗi lượt một bộ phận
    obs_mode: str = "legacy"      # "legacy": có overlay/score (cũ) | "clean": chỉ render + Hullyeah audit + bbox (test-time)
    obs_maps: bool = False        # thêm ảnh lỗi pháp tuyến (nerr.png) vào quan sát khi có normal map (chỉ legacy)


@dataclass
class Session:
    task: dict
    cfg: SessionConfig = field(default_factory=SessionConfig)
    turn: int = 0
    stage_i: int = 0
    stage_turns: int = 0
    since_best: int = 0
    done: bool = False
    cur: Program | None = None
    cur_ev: dict | None = None
    best: Program | None = None
    best_ev: dict | None = None
    best_turn: int = -1
    history: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    log: list = field(default_factory=list)
    _pending: dict | None = None
    _gain: float = 0.0
    _done_flag: bool = False
    _auto_focus: list | None = None
    fit_counts: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ tiện ích
    @property
    def id(self) -> str:
        return str(self.task["id"])

    @property
    def stage(self) -> str:
        return self.cfg.stages[min(self.stage_i, len(self.cfg.stages) - 1)][0]

    @staticmethod
    def total(ev) -> float | None:
        return None if ev is None else ev["score"].get("total")

    def ok(self, ev) -> bool:
        return bool(ev and ev["score"].get("ok"))

    # ------------------------------------------------------------------ quan sát
    def _img_note(self, with_render: bool) -> str:
        n = len(self.task["images"])
        ref = f"1-{n} reference views" if n > 1 else "1 reference image"
        if n == 4:
            ref += " (azimuth 45, 135, 225, 315 deg; camera 25 deg above; the object's front faces -Y)"
        if not with_render:
            return ref
        note = (f"{ref}; {n + 1}-{n + 4} renders of YOUR current program from the same 4 cameras; {n + 5} overlay of "
                "your silhouette on the reference (light grey = match, red = missing in yours, blue = extra in "
                "yours, black lines = part borders, labels = your part names)")
        if self._nerr_path():
            note += (f"; {n + 6} surface-direction error from the normal maps (blue = surface faces the right way, "
                     "red = off by 45° or more, green = missing, pink = extra)")
        return note

    def _nerr_path(self):
        if not self.cfg.obs_maps or not self.ok(self.cur_ev):
            return None
        rep = self.cur_ev.get("report") or {}
        return rep.get("nerr") if rep.get("overlay") and rep.get("nerr") else None

    def _img_note_clean(self, n_ref: int, with_render: bool) -> str:
        if n_ref == 0:
            ref = "No reference image (text-to-3D)"
        elif n_ref == 1:
            ref = "1 reference image"
        else:
            ref = f"1-{n_ref} reference images (views of the target object)"
        if not with_render:
            return ref
        r0, r1 = n_ref + 1, n_ref + 4
        return f"{ref}; {r0}-{r1} renders of YOUR current program (azimuth 45, 135, 225, 315 deg; el 25 deg; front faces -Y)"

    def _observe_clean(self) -> dict:
        refs = list(self.task.get("images") or [])
        n_ref = len(refs)
        prompt = str(self.task.get("prompt") or "").strip()
        if self.cur is None:
            img_note = f"Images: {self._img_note_clean(n_ref, False)}.\n" if n_ref > 0 else ""
            task_block = f"Task: {prompt}\n" if prompt else ""
            text = (START_ONE_CLEAN if self.cfg.mode == "one_part" else START_CLEAN).format(
                img_note=img_note, task_block=task_block
            )
            return {"text": text, "images": refs, "n_ref": n_ref, "turn": self.turn, "stage": self.stage, "done": self.done}

        has_render = self.ok(self.cur_ev)
        images = list(refs)
        if has_render:
            od = self.cur_ev["out_dir"]
            images += [os.path.join(od, f"color_{a:03d}.png") for a in (45, 135, 225, 315)]
        L = [f"Images: {self._img_note_clean(n_ref, has_render)}."]
        if prompt:
            L.append(f"Task: {prompt}")
        L.append("")
        L.append(f"Turn {self.turn + 1}/{self.cfg.max_turns}")
        if has_render:
            res = self.cur_ev.get("res") or {}
            L += format_self_audit(res, self.cur.names, self.cfg.tri_budget)
        else:
            L.append("Your program does not run yet, so there is no render.")
        if self.history:
            L.append("History: " + " | ".join(self.history[-self.cfg.history:]))
        if self.notes:
            L += self.notes
            self.notes = []
        rules = EDIT_ONE_CLEAN if self.cfg.mode == "one_part" else EDIT_RULES_CLEAN
        L += ["", "Current program:", "```forma", self.cur.to_code().rstrip(), "```", "", rules]
        return {"text": "\n".join(L), "images": images, "n_ref": n_ref, "turn": self.turn, "stage": self.stage, "done": self.done}

    def observe(self) -> dict:
        """{'text', 'images' (đường dẫn), 'n_ref', 'turn', 'stage', 'done'}."""
        if self.cfg.obs_mode == "clean":
            return self._observe_clean()
        refs = list(self.task.get("images") or [])
        n_ref = len(refs)
        if self.cur is None:
            text = (START_ONE if self.cfg.mode == "one_part" else START).format(img_note=self._img_note(False))
            return {"text": text, "images": refs, "n_ref": n_ref, "turn": self.turn, "stage": self.stage, "done": self.done}
        has_render = self.ok(self.cur_ev)
        images = list(refs)
        if has_render:
            od = self.cur_ev["out_dir"]
            images += [os.path.join(od, f"color_{a:03d}.png") for a in (45, 135, 225, 315)]
            if self.cur_ev.get("report") and self.cur_ev["report"].get("overlay"):
                images.append(self.cur_ev["report"]["overlay"])
            if self._nerr_path():
                images.append(self._nerr_path())
        L = [f"Images: {self._img_note(has_render)}.", ""]
        left = self.cfg.stages[self.stage_i][1] - self.stage_turns
        L.append(f"Turn {self.turn + 1}/{self.cfg.max_turns} | stage {self.stage_i + 1}/{len(self.cfg.stages)}: "
                 f"{STAGE_TEXT.get(self.stage, self.stage)} ({left} turn(s) left in this stage)")
        if has_render:
            s = self.cur_ev["score"]
            res = self.cur_ev.get("res") or {}

            def f(k):
                return "n/a" if s.get(k) is None else f"{s[k]:.2f}"
            L.append(f"Score {s['total']:.3f} (best {self.total(self.best_ev):.3f} at turn {self.best_turn + 1}) | "
                     f"silhouette IoU {f('iou')} | 3D F-score {f('f_5')} | look {f('sem')} | edges {f('edge')} | "
                     + (f"surface {f('nrm')} | " if s.get("nrm") is not None else "")
                     + f"triangles {s.get('tris') or 0:,}/{self.cfg.tri_budget:,}")
            if (s.get("tris") or 0) > self.cfg.tri_budget:
                L.append("Over the triangle budget: use fewer sides/segments or fewer copies.")
            nf = res.get("floating_parts") or 0
            if nf and (s.get("pen_islands") or 0) > 0:      # mục tiêu cũng có mảnh rời thì không phạt / không nhắc
                big, tiny = res.get("floating_macro") or 0, res.get("floating_micro") or 0
                kinds = ", ".join(x for x in (f"{big} large" if big else "", f"{tiny} tiny" if tiny else "") if x)
                L.append(f"Floating pieces: {nf} piece(s) ({kinds}) do not touch the main body "
                         "(penalized; make parts overlap slightly).")
            fw = list(dict.fromkeys(str(w) for w in ((res.get("forma") or {}).get("warnings") or [])
                                    if "__model" not in str(w) and "t2a_model" not in str(w)))
            if fw:
                L.append("Forma warnings: " + "; ".join(fw[:6]))
            rep = self.cur_ev.get("report")
            if rep:
                L.append(format_report(rep, self.stage))
        else:
            L.append("Your program does not run yet, so there is no render.")
        if self.history:
            L.append("History: " + " | ".join(self.history[-self.cfg.history:]))
        if self.notes:
            L += self.notes
            self.notes = []
        rules = EDIT_ONE if self.cfg.mode == "one_part" else EDIT_RULES
        L += ["", "Current program:", "```forma", self.cur.to_code().rstrip(), "```", "", rules]
        return {"text": "\n".join(L), "images": images, "n_ref": n_ref, "turn": self.turn, "stage": self.stage, "done": self.done}

    # ------------------------------------------------------------------ hành động
    def prepare(self, text: str) -> str | None:
        """Áp đầu ra của model. Trả về mã cần chấm, hoặc None khi không có gì để chấm (done/revert/rỗng)."""
        first = self.cur is None
        act = parse_action(text or "", first_turn=first)
        base = self.cur
        if act.revert and self.best is not None:
            base = self.best
        rec = {"id": self.id, "turn": self.turn, "stage": self.stage, "action": text,
               "code_before": None if self.cur is None else self.cur.to_code(),
               "total_before": self.total(self.cur_ev)}
        if act.full is None and base is None:
            act.full = Program()  # lượt đầu không có code
        new, changes = apply_action(base or Program(), act)
        touched = new.names + ["setup"] if ("rewrite", "*") in changes else [n for k, n in changes if k != "delete"]
        if changes:
            new, fixes = repair(new, touched)
            act.warnings += [f"auto-fixed {f}" for f in fixes]
        rec.update(changes=changes, warnings=list(act.warnings), done=act.done, revert=act.revert)
        self.notes += [f"Note: {w}." for w in act.warnings]
        self._pending = {"rec": rec, "prog": new, "changes": changes, "done": act.done, "revert": act.revert}
        if act.revert and self.best is not None and not changes:
            return None
        if not changes:
            return None
        code = new.to_code()
        return code if code.strip() else None

    def commit(self, ev: dict | None, finish: bool = True):
        """Nhận kết quả chấm của mã từ prepare() (None nếu prepare trả None). finish=False: chưa sang lượt mới
        (để chạy bước tự động rồi gọi finish_turn())."""
        p = self._pending or {}
        rec, new, changes = p.get("rec", {}), p.get("prog"), p.get("changes", [])
        prev_total = self.total(self.cur_ev)
        prev_ok = self.ok(self.cur_ev)
        label = f"t{self.turn + 1} {describe(changes)}"
        accepted = False
        if ev is None:
            if p.get("revert") and self.best is not None:
                self.cur, self.cur_ev = self.best.copy(), self.best_ev
                label = f"t{self.turn + 1} reverted to best"
                accepted = True
            elif not p.get("done"):
                self.notes.append("Note: your reply contained no part edits.")
                label += " (nothing to apply)"
        elif not self.ok(ev):
            s = ev["score"]
            where = f" in part '{s['error_part']}'" if s.get("error_part") else ""
            tb = (s.get("traceback") or "").strip()
            msg = f"Your last edit FAILED{where}: {s.get('error')}" + (f"\n{tb[-700:]}" if tb else "")
            if self.ok(self.cur_ev):
                msg += "\nIt was NOT applied; the program below is the last one that ran."
            else:  # chưa có bản chạy được: giữ bản lỗi để model sửa tiếp
                self.cur, self.cur_ev = new, ev
            self.notes.append(msg)
            label += f": ERROR {str(s.get('error'))[:60]}" + (" (not applied)" if self.cur is not new else "")
        else:
            t = ev["score"]["total"]
            res = ev.get("res") or {}
            clean_mode = self.cfg.obs_mode == "clean"
            if self.cfg.accept == "improve" and prev_ok and t < prev_total - self.cfg.tol:
                if clean_mode:
                    self.notes.append("Your edit was rolled back to keep the previous program.")
                    label += " (rolled back)"
                else:
                    self.notes.append(f"Your edit scored {t:.3f} < {prev_total:.3f} and was rolled back.")
                    label += f" -> {t:.3f} (rolled back)"
            else:
                self.cur, self.cur_ev, accepted = new, ev, True
                if clean_mode:
                    tris = int(res.get("tris") or ev["score"].get("tris") or 0)
                    nf = int(res.get("floating_parts") or ev["score"].get("floating_parts") or 0)
                    fl_s = f", {nf} floating" if nf > 0 else ""
                    label += f" (ok{fl_s}, {tris:,} tris)"
                else:
                    d = f" ({t - prev_total:+.3f})" if prev_ok else ""
                    label += f" -> {t:.3f}{d}"
            self._update_best(new, ev)
        self.history.append(label)
        rec.update(total=None if ev is None else ev["score"].get("total"), ok=self.ok(ev),
                   error=None if ev is None else ev["score"].get("error"), accepted=accepted,
                   code_after=None if new is None else new.to_code(),
                   out_dir=None if ev is None else ev.get("out_dir"))
        self.log.append(rec)
        self._done_flag = bool(p.get("done"))
        self._auto_focus = None
        if accepted and ev is not None:
            self._auto_focus = (new.names if ("rewrite", "*") in changes or rec["turn"] == 0
                                else [n for k, n in changes if k in ("edit", "add")])
        self._pending = None
        if finish:
            self.finish_turn()

    def _update_best(self, prog, ev):
        t = self.total(ev)
        if self.best_ev is None or t > self.total(self.best_ev):
            gain = t - (self.total(self.best_ev) if self.best_ev else -1.0)
            self.best, self.best_ev, self.best_turn = prog.copy(), ev, self.turn
            self._gain = max(self._gain, gain)

    # ------------------------------------------------------------------ bước tự động
    def auto_job(self, cfg: AutoConfig):
        """Generator tự động cho lượt vừa nhận (None nếu lượt này không có gì để tinh chỉnh)."""
        if self._auto_focus is None or not self.ok(self.cur_ev):
            return None
        return automate(self.cur, self.cur_ev, self.task, self._auto_focus, cfg, first_turn=self.turn == 0,
                        counts=self.fit_counts)

    def polish_job(self, cfg: AutoConfig):
        """Cuối phiên: khớp lần lượt mọi bộ phận (rồi màu) của chương trình tốt nhất."""
        if self.best is None or not self.ok(self.best_ev) or not cfg.polish:
            return None
        from .auto import polish_config
        return automate(self.best, self.best_ev, self.task, self.best.names, polish_config(cfg), first_turn=True)

    def adopt_polish(self, r):
        """Nhận kết quả đánh bóng nếu tốt hơn best; ghi một bản ghi riêng (stage 'polish') vào log."""
        if r is None:
            return
        before = self.total(self.best_ev)
        ok = bool(r.notes) and self.ok(r.ev) and self.total(r.ev) > before + 1e-6
        self.log.append({"id": self.id, "turn": self.turn, "stage": "polish", "changes": [], "action": None,
                         "total": before, "ok": True, "accepted": ok, "out_dir": self.best_ev.get("out_dir"),
                         "auto": {"notes": r.notes, "steps": r.steps, "total": self.total(r.ev), "accepted": ok,
                                  "code": r.prog.to_code(), "out_dir": None if r.ev is None else r.ev.get("out_dir")}})
        if ok:
            self.cur, self.cur_ev = r.prog, r.ev
            self.best, self.best_ev, self.best_turn = r.prog.copy(), r.ev, self.turn

    def adopt_auto(self, r):
        """Nhận AutoResult: chỉ thay chương trình hiện tại khi điểm đầy đủ không giảm."""
        if r is None or not self.log:
            return
        rec = self.log[-1]
        before = self.total(self.cur_ev)
        rec["auto"] = {"notes": r.notes, "steps": r.steps, "total": self.total(r.ev),
                       "code": r.prog.to_code(), "out_dir": None if r.ev is None else r.ev.get("out_dir")}
        for st in r.steps:
            for n in st.get("fit_tried", []):
                self.fit_counts[n] = self.fit_counts.get(n, 0) + 1
        if r.notes and self.ok(r.ev) and self.total(r.ev) >= before - 1e-6:
            self.cur, self.cur_ev = r.prog, r.ev
            self._update_best(r.prog, r.ev)
            self.notes.append("Harness auto-tuning after your turn: " + "; ".join(r.notes)
                              + f". Score {before:.3f} -> {self.total(r.ev):.3f}.")
            self.history[-1] += f", auto -> {self.total(r.ev):.3f}"
            rec["auto"]["accepted"] = True
        else:
            rec["auto"]["accepted"] = False

    def finish_turn(self):
        """Cập nhật tiến độ: lượt, giai đoạn, chững lại, kết thúc."""
        gain, self._gain = self._gain, 0.0
        if self.log and self.log[-1].get("ok"):
            self.since_best = 0 if gain >= self.cfg.min_gain else self.since_best + 1
        self.turn += 1
        self.stage_turns += 1
        budget = self.cfg.stages[self.stage_i][1]
        stalled = self.ok(self.cur_ev) and self.since_best >= self.cfg.plateau
        done = self._done_flag
        if done or self.stage_turns >= budget or stalled:
            if self.ok(self.cur_ev) or self.stage_turns >= budget:
                self._next_stage(reason="done" if done else "stalled" if stalled else "budget")
        if self.turn >= self.cfg.max_turns:
            self.done = True

    def _next_stage(self, reason: str):
        if self.stage_i + 1 >= len(self.cfg.stages):
            self.done = True
            return
        self.stage_i += 1
        self.stage_turns, self.since_best = 0, 0
        self.notes.append(f"Moving on to stage {self.stage_i + 1}: {STAGE_TEXT.get(self.stage, self.stage)}")

    def result(self) -> dict:
        return {"id": self.id, "code": None if self.best is None else self.best.to_code(),
                "reward": self.total(self.best_ev), "best_turn": self.best_turn, "turns": self.turn,
                "parts": [] if self.best is None else self.best.names,
                "score": None if self.best_ev is None else {k: v for k, v in self.best_ev["score"].items()
                                                            if isinstance(v, (int, float, str, bool)) or v is None},
                "images": self.task.get("images"), "license": (self.task.get("meta") or {}).get("license")}


# ---------------------------------------------------------------------------------------------- chấm theo lô
JOB_EXTRA = {"part_ids": True, "mat_ids": True, "parts": True}
FIT_EXTRA = {"parts": True, "points": 2048}


def evaluate(rewarder, items: list, tag: str) -> list:
    """Chấm đầy đủ. items: [(task, code)] → [ev] với ev = {'score', 'res' (result.json), 'report', 'out_dir', 'code'}."""
    if not items:
        return []
    scores = rewarder.score(list(items), tag=tag, keep=set(range(len(items))), job_extra=JOB_EXTRA)
    evs = []
    for (task, code), sc in zip(items, scores):
        od = sc.get("out_dir")
        res = {}
        if od and os.path.exists(os.path.join(od, "result.json")):
            with open(os.path.join(od, "result.json"), encoding="utf-8") as f:
                res = json.load(f)
        rep = None
        if sc.get("ok") and od:
            try:
                rep = analyze(task["target_dir"], od, res, sc)
            except Exception as e:  # phản hồi hỏng không được làm hỏng cả phiên
                rep = None
                sc = dict(sc, feedback_error=f"{type(e).__name__}: {e}")
        evs.append({"score": sc, "res": res, "report": rep, "out_dir": od, "code": code})
    return evs


def evaluate_fit(rewarder, items: list, tag: str) -> list:
    """Chấm rẻ cho bước khớp số (rewarder riêng: ảnh xám 128 px, 1 sample, không DINO). Trả về list dict điểm."""
    if not items:
        return []
    return rewarder.score(list(items), tag=tag, keep=set(), job_extra=FIT_EXTRA)
