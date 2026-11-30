"""Loss/advantage cho post-training trên một GPU (thuần torch, không phụ thuộc trainer).

Quy ước tensor (một micro-batch gồm B chuỗi completion, đã pad phải tới T):
  logp      [B,T]  log-prob token completion dưới policy hiện tại (có grad)
  old_logp  [B,T]  log-prob dưới policy sinh mẫu (behavior; vLLM hoặc snapshot) — không grad
  ref_logp  [B,T]  log-prob dưới mô hình tham chiếu (SFT) — cho KL / VOPD
  t_logp    [B,T]  log-prob dưới teacher — cho OPD/VOPD
  mask      [B,T]  1 cho token completion hợp lệ
  adv       [B] hoặc [B,T]  advantage (chuỗi hoặc theo token)

Thuật toán:
  * group_advantages: GRPO (chuẩn hoá std), Dr.GRPO (không chia std), RLOO; lọc nhóm zero-variance (DAPO).
  * policy_loss(kind=...):
      'grpo'  — PPO-clip theo token, gộp theo chuỗi rồi trung bình (GRPO gốc)
      'dapo'  — PPO-clip bất đối xứng (clip-higher), gộp token-level trên cả batch
      'drgrpo'— PPO-clip, chia hằng số max_len (không thiên vị độ dài)
      'gspo'  — tỉ lệ IS mức chuỗi (trung bình hình học), clip mức chuỗi (ổn định nhất cho multi-turn, ARLArena)
      'cispo' — REINFORCE với trọng số IS bị cắt và stop-grad (ScaleRL: tốt nhất về scaling)
  * truncated IS khi behavior ≠ learner (vLLM bf16 vs trainer): nhân min(ratio_behav, C).
  * kl_k3: ước lượng KL k3 (Schulman) theo token.
  * opd_advantage: on-policy distillation (Thinking Machines) — reverse KL theo token: logpT − logpS.
  * vopd_advantage: VOPD (2611.30325) bản lite với ước lượng token mẫu:
        A_t = (logpT − logpS) + λ·c_x·(logpT − logpref),
        c_x = tương quan trong nhóm giữa reward verifier và Σ_t(logpT − logpref) của từng mẫu.
    c_x > 0 ⇒ teacher "đồng ý" với verifier trên prompt này ⇒ đẩy mạnh theo teacher; c_x ≤ 0 ⇒ chỉ OPD thuần
    (ta kẹp c_x ≥ 0 mặc định để không đẩy ngược teacher khi tín hiệu nhiễu).
  * combine: trộn advantage RL (verifier) và OPD theo hệ số, cho lịch "OPD trước rồi RL" (Sequential Beats Joint).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


# ------------------------------------------------------------------------------------------------ advantage
def group_advantages(rewards: torch.Tensor, group_size: int, mode: str = "drgrpo", eps: float = 1e-6):
    """rewards [N] với N = G·group_size, xếp liên tiếp theo nhóm prompt.
    Trả về (adv [N], keep [N] bool): keep=False cho nhóm zero-variance (mọi mẫu cùng reward → không học được gì).
    mode: 'grpo' (chia std), 'drgrpo' (chỉ trừ mean), 'rloo' (leave-one-out baseline)."""
    r = rewards.float().view(-1, group_size)
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, keepdim=True, unbiased=False)
    if mode == "grpo":
        adv = (r - mean) / (std + eps)
    elif mode == "drgrpo":
        adv = r - mean
    elif mode == "rloo":
        adv = (r - (r.sum(dim=1, keepdim=True) - r) / max(group_size - 1, 1))
    else:
        raise ValueError(mode)
    keep = (std > eps).expand_as(r)
    return adv.reshape(-1), keep.reshape(-1)


def masked_mean(x, mask, dim=None):
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp_min(1)
    return (x * mask).sum(dim) / mask.sum(dim).clamp_min(1)


def _expand_adv(adv, mask):
    return adv if adv.dim() == 2 else adv[:, None].expand_as(mask)


def kl_k3(logp, ref_logp):
    """KL(π‖π_ref) ước lượng k3 theo token: exp(ref−p) − (ref−p) − 1 (≥ 0, không chệch)."""
    d = (ref_logp - logp).clamp(-20, 20)
    return torch.exp(d) - d - 1


# ------------------------------------------------------------------------------------------------ policy loss
@dataclass
class LossConfig:
    kind: str = "cispo"          # grpo | dapo | drgrpo | gspo | cispo
    clip_low: float = 0.2
    clip_high: float = 0.28      # DAPO clip-higher
    gspo_clip: float = 3e-4      # GSPO clip mức chuỗi (rất hẹp, theo bài gốc)
    cispo_max: float = 5.0       # CISPO: trần trọng số IS (ScaleRL dùng ~4–5)
    tis_cap: float = 2.0         # truncated IS cho lệch behavior/learner; 0 = tắt
    kl_coef: float = 0.0         # Dr.GRPO/DAPO thường bỏ KL
    max_len: int = 8192          # hằng chuẩn hoá cho drgrpo


def policy_loss(logp, old_logp, adv, mask, cfg: LossConfig, ref_logp=None, behav_logp=None):
    """Trả về (loss scalar, stats dict). old_logp = policy lúc bắt đầu bước (cho clip);
    behav_logp = logp của engine sinh mẫu (vLLM) nếu khác old_logp → truncated IS."""
    mask = mask.float()
    adv_t = _expand_adv(adv, mask).float()
    log_ratio = (logp - old_logp).clamp(-20, 20)
    ratio = torch.exp(log_ratio)
    stats = {}
    tis = None
    if behav_logp is not None and cfg.tis_cap > 0:
        tis = torch.exp((old_logp - behav_logp).clamp(-20, 20)).clamp(max=cfg.tis_cap).detach()

    k = cfg.kind
    if k in ("grpo", "dapo", "drgrpo"):
        hi = cfg.clip_high if k == "dapo" else cfg.clip_low
        pg1 = -adv_t * ratio
        pg2 = -adv_t * ratio.clamp(1 - cfg.clip_low, 1 + hi)
        per_tok = torch.maximum(pg1, pg2)
        if tis is not None:
            per_tok = per_tok * tis
        if k == "grpo":
            loss = masked_mean(masked_mean(per_tok, mask, dim=1), torch.ones(mask.shape[0], device=mask.device))
        elif k == "dapo":
            loss = masked_mean(per_tok, mask)
        else:
            loss = (per_tok * mask).sum() / (mask.shape[0] * cfg.max_len)
        stats["clip_frac"] = masked_mean(((ratio < 1 - cfg.clip_low) | (ratio > 1 + hi)).float(), mask).item()
    elif k == "gspo":
        # s_i = exp(mean_t log_ratio); gradient đi qua từng token với trọng số s_i (stop-grad) — công thức GSPO-token
        seq_lr = masked_mean(log_ratio, mask, dim=1)
        s = torch.exp(seq_lr)
        s_tok = torch.exp(seq_lr.detach()[:, None] + logp - logp.detach())  # = s_i nhưng grad theo từng token
        a = adv_t[:, 0] if adv.dim() == 1 else masked_mean(adv_t, mask, dim=1)
        clipped = s.detach().clamp(1 - cfg.gspo_clip, 1 + cfg.gspo_clip)
        use_clip = ((a > 0) & (s.detach() > clipped)) | ((a < 0) & (s.detach() < clipped))
        per_tok = -a[:, None] * s_tok
        per_tok = torch.where(use_clip[:, None], (-a[:, None] * clipped[:, None]).expand_as(per_tok), per_tok)
        if tis is not None:
            per_tok = per_tok * tis
        loss = masked_mean(masked_mean(per_tok, mask, dim=1), torch.ones(mask.shape[0], device=mask.device))
        stats["clip_frac"] = use_clip.float().mean().item()
    elif k == "cispo":
        w = ratio.detach().clamp(max=cfg.cispo_max)
        if tis is not None:
            w = w * tis
        per_tok = -adv_t * w * logp
        loss = masked_mean(per_tok, mask)
        stats["clip_frac"] = masked_mean((ratio.detach() > cfg.cispo_max).float(), mask).item()
    else:
        raise ValueError(k)

    if cfg.kl_coef > 0 and ref_logp is not None:
        kl = masked_mean(kl_k3(logp, ref_logp), mask)
        loss = loss + cfg.kl_coef * kl
        stats["kl"] = kl.item()
    stats["ratio_mean"] = masked_mean(ratio.detach(), mask).item()
    stats["entropy_proxy"] = -masked_mean(logp.detach(), mask).item()
    return loss, stats


# ------------------------------------------------------------------------------------------------ distillation
def opd_advantage(s_logp, t_logp, mask, clip: float = 10.0):
    """On-policy distillation: advantage theo token = −(reverse KL ước lượng mẫu) = logpT − logpS.
    Dùng với policy_loss (vd 'cispo'/'dapo') như advantage token-level; s_logp phải là logp lúc sinh (không grad)."""
    return ((t_logp - s_logp).clamp(-clip, clip) * mask).detach()


def vopd_coef(rewards, t_logp, ref_logp, mask, group_size: int, clamp_nonneg: bool = True, eps: float = 1e-6):
    """c_x cho từng nhóm prompt: corr( r_i , Σ_t (logpT − logpref)_i ). Trả về [N] (lặp lại trong nhóm)."""
    g = ((t_logp - ref_logp) * mask).sum(1).float().view(-1, group_size)
    r = rewards.float().view(-1, group_size)
    gc, rc = g - g.mean(1, keepdim=True), r - r.mean(1, keepdim=True)
    c = (gc * rc).sum(1) / (gc.pow(2).sum(1).sqrt() * rc.pow(2).sum(1).sqrt() + eps)
    if clamp_nonneg:
        c = c.clamp_min(0)
    return c[:, None].expand(-1, group_size).reshape(-1)


def vopd_advantage(s_logp, t_logp, ref_logp, mask, rewards, group_size: int, lam: float = 1.0,
                   clip: float = 10.0, clamp_nonneg: bool = True):
    """VOPD-lite: A_t = (logpT − logpS) + λ·c_x·(logpT − logpref). Trả về (adv [B,T], c_x [B])."""
    c = vopd_coef(rewards, t_logp, ref_logp, mask, group_size, clamp_nonneg)
    a = (t_logp - s_logp).clamp(-clip, clip) + lam * c[:, None] * (t_logp - ref_logp).clamp(-clip, clip)
    return (a * mask).detach(), c


def combine(rl_adv, opd_adv, mask, w_rl: float, w_opd: float):
    """Trộn advantage chuỗi của verifier với advantage token của teacher. rl_adv [B] hoặc [B,T]."""
    return (w_rl * _expand_adv(rl_adv, mask).float() + w_opd * opd_adv.float()) * mask


# ------------------------------------------------------------------------------------------------ logprob tiện ích
def token_logprobs(logits, labels, chunk: int = 1024):
    """log softmax(logits)[labels] theo khối thời gian — tránh vật hoá [B,T,V] fp32 (vocab Qwen ~248K).
    logits [B,T,V] (bf16 ok), labels [B,T] → [B,T] fp32."""
    out = []
    for s in range(0, logits.shape[1], chunk):
        lg = logits[:, s:s + chunk].float()
        lp = lg.gather(-1, labels[:, s:s + chunk, None]).squeeze(-1) - torch.logsumexp(lg, dim=-1)
        out.append(lp)
    return torch.cat(out, dim=1)
