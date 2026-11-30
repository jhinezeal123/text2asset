"""F-score / normal consistency / Chamfer trên đám điểm (chỉ numpy).  python -m pytest -q posttrain/tests/test_reward_surface.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.reward import RewardConfig, _surface_metrics, _transform_points  # noqa: E402
from sft import eval_bg  # noqa: E402


def _plane(n=2000, seed=0, z=0.0):
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(-1, 1, (n, 2)), np.full(n, z)].astype(np.float32)
    N = np.tile(np.array([[0, 0, 1]], np.float32), (n, 1))
    return P, N


def test_identical_clouds_perfect():
    P, N = _plane()
    m = _surface_metrics(P, P, (0.04, 0.10), N, N)
    assert m["chamfer"] < 1e-9 and m["f_2"] == m["f_5"] == 1.0 and abs(m["nc"] - 1.0) < 1e-6


def test_fscore_thresholds_and_keys():
    P, _ = _plane(seed=0)
    Q, _ = _plane(seed=1, z=0.07)  # lệch 0.07: ngoài τ 2% (0.04), trong τ 5% (0.10)
    m = _surface_metrics(P, Q, (0.04, 0.10))
    assert m["f_2"] < 0.05 and m["f_5"] > 0.95
    assert {"prec_2", "rec_2", "prec_5", "rec_5"} <= set(m) and "nc" not in m


def test_fscore_precision_recall_asymmetry():
    """Ứng viên chỉ phủ nửa mục tiêu: precision cao, recall ~0.5."""
    Q, _ = _plane(4000, seed=2)
    P = Q[Q[:, 0] < 0]
    m = _surface_metrics(P, Q, (0.10,))
    assert m["prec_5"] > 0.99 and 0.4 < m["rec_5"] < 0.6


def test_normal_consistency_detects_wrong_orientation():
    P, N = _plane()
    # mặt phẳng đứng cắt qua: pháp tuyến vuông góc → NC thấp; pháp tuyến ngược chiều vẫn tính là khớp
    m_flip = _surface_metrics(P, P, (0.1,), N, -N)
    assert abs(m_flip["nc"] - 1.0) < 1e-6
    Nside = np.tile(np.array([[1, 0, 0]], np.float32), (len(P), 1))
    assert _surface_metrics(P, P, (0.1,), N, Nside)["nc"] < 1e-6


def test_transform_points_rotates_normals():
    N = np.array([[1, 0, 0]], np.float32)
    out = _transform_points(N, 1, False)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0) and abs(out[0, 2]) < 1e-6


def test_config_calibration_defaults():
    c = RewardConfig()
    assert c.sem_floor < 0.42 and c.cd_tau >= 0.1  # trung vị DINO 0.42, Chamfer 0.19 trên eval nền v2
    assert round(c.fs_taus[c.fs_main] * 50) == 5


def test_metric_report_spearman_and_suspects():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        f5 = float(rng.uniform(0, 1))
        rows.append({"id": str(i), "ok_score": True, "iou": f5 if i % 10 else 0.95, "edge": f5, "sem_cos": f5,
                     "f_2": f5 / 2, "f_5": f5 if i % 10 else 0.01, "nc": f5, "chamfer": 1 - f5})
    rep = eval_bg.metric_report(rows)
    assert rep["n"] == 40 and rep["spearman"]["f_5"]["f_2"] > 0.8
    assert {s["id"] for s in rep["suspects"]} >= {"0", "10", "20", "30"}  # IoU cao nhưng F@5% thấp
