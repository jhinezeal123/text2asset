"""Unit test thuật toán (CPU): python -m pytest -q tests/test_losses.py"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from algo.losses import (LossConfig, group_advantages, kl_k3, opd_advantage, policy_loss,  # noqa: E402
                         token_logprobs, vopd_advantage, vopd_coef)


def test_group_advantages_modes_and_zero_variance():
    r = torch.tensor([1.0, 0.0, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2])
    a, keep = group_advantages(r, 4, "drgrpo")
    assert torch.allclose(a[:4], torch.tensor([0.5, -0.5, 0.0, 0.0]))
    assert keep[:4].all() and not keep[4:].any()
    a, _ = group_advantages(r, 4, "grpo")
    assert abs(a[:4].std(unbiased=False).item() - 1) < 1e-3
    a, _ = group_advantages(r, 4, "rloo")
    assert abs(a[0].item() - (1.0 - 1.0 / 3)) < 1e-6


def test_token_logprobs_chunked_matches_full():
    torch.manual_seed(0)
    lg = torch.randn(2, 37, 50)
    lab = torch.randint(0, 50, (2, 37))
    full = torch.log_softmax(lg, -1).gather(-1, lab[..., None]).squeeze(-1)
    assert torch.allclose(token_logprobs(lg, lab, chunk=8), full, atol=1e-5)


def _setup(B=4, T=6):
    torch.manual_seed(1)
    logp = (-torch.rand(B, T) * 3).requires_grad_(True)
    mask = torch.ones(B, T)
    mask[0, 4:] = 0
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    return logp, mask, adv


def test_on_policy_gradient_equals_reinforce_for_all_kinds():
    """Khi old = logp (on-policy, ratio=1) mọi biến thể phải cho gradient cùng hướng REINFORCE: −A·∇logp."""
    for kind in ("grpo", "dapo", "drgrpo", "gspo", "cispo"):
        logp, mask, adv = _setup()
        loss, st = policy_loss(logp, logp.detach(), adv, mask, LossConfig(kind=kind, max_len=6))
        loss.backward()
        g = logp.grad
        for i in range(4):
            valid = mask[i] > 0
            # dấu gradient token = −dấu advantage, đồng đều trong chuỗi
            assert (torch.sign(g[i][valid]) == -torch.sign(adv[i])).all(), kind
            assert (g[i][~valid] == 0).all(), kind
        assert abs(st["ratio_mean"] - 1) < 1e-6


def test_ppo_clip_blocks_gradient_outside_trust_region():
    logp, mask, adv = _setup()
    old = (logp.detach() - 0.5)   # ratio = e^0.5 ≈ 1.65 > 1+clip
    loss, st = policy_loss(logp, old, adv, mask, LossConfig(kind="dapo"))
    loss.backward()
    # A>0 & ratio>1+ε → bị cắt (grad 0); A<0 → không bị cắt
    assert (logp.grad[0] == 0).all() and (logp.grad[2] == 0).all()
    assert (logp.grad[1][mask[1] > 0] != 0).all()
    assert st["clip_frac"] > 0.9


def test_cispo_keeps_gradient_but_caps_weight():
    logp, mask, adv = _setup()
    old = logp.detach() - 3.0     # ratio ≈ 20 → trọng số bị kẹp ở 5 nhưng vẫn có gradient
    loss, _ = policy_loss(logp, old, adv, mask, LossConfig(kind="cispo", cispo_max=5.0))
    loss.backward()
    n = mask.sum()
    assert torch.allclose(logp.grad[1, 0], torch.tensor(1.0 * 5.0 / n.item()), atol=1e-5)


def test_gspo_sequence_clip():
    logp, mask, adv = _setup()
    old = logp.detach().clone()
    old[0] -= 0.01                 # chuỗi 0 lệch nhẹ (s≈1.01 > 1+3e-4), A>0 → bị cắt
    loss, st = policy_loss(logp, old, adv, mask, LossConfig(kind="gspo"))
    loss.backward()
    assert (logp.grad[0] == 0).all() and (logp.grad[1][mask[1] > 0] != 0).all()


def test_truncated_is_caps():
    logp, mask, adv = _setup()
    behav = logp.detach() - 5.0    # behavior rất khác → hệ số TIS kẹp ở 2
    l1, _ = policy_loss(logp, logp.detach(), adv, mask, LossConfig(kind="cispo", tis_cap=2.0), behav_logp=behav)
    l0, _ = policy_loss(logp, logp.detach(), adv, mask, LossConfig(kind="cispo", tis_cap=0))
    assert torch.allclose(l1, 2 * l0)


def test_kl_k3_nonneg_zero_at_equal():
    a = torch.randn(3, 5)
    assert torch.allclose(kl_k3(a, a), torch.zeros(3, 5))
    assert (kl_k3(a, a + torch.randn(3, 5)) >= 0).all()


def test_opd_and_vopd():
    torch.manual_seed(2)
    G, T = 4, 5
    s = -torch.rand(2 * G, T)
    ref = s.clone()
    mask = torch.ones(2 * G, T)
    # nhóm 0: teacher tăng logp đúng ở mẫu có reward cao → c≈1; nhóm 1: ngược lại → c<0 → kẹp 0
    r = torch.tensor([0.0, 0.3, 0.6, 1.0, 0.0, 0.3, 0.6, 1.0])
    bump = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.3, 0.2, 0.1, 0.0])
    t = s + bump[:, None]
    c = vopd_coef(r, t, ref, mask, G)
    assert c[:G].min() > 0.99 and (c[G:] == 0).all()
    a_opd = opd_advantage(s, t, mask)
    a_v, _ = vopd_advantage(s, t, ref, mask, r, G, lam=1.0)
    assert torch.allclose(a_v[G:], a_opd[G:])            # c=0 → VOPD = OPD
    assert torch.allclose(a_v[:G], 2 * a_opd[:G], atol=1e-2)  # ref=s → hạng VOPD ≈ c·(T−S)
    c_raw = vopd_coef(r, t, ref, mask, G, clamp_nonneg=False)
    assert c_raw[G:].max() < -0.99
