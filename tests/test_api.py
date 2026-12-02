"""FastAPI 端到端测试。"""

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _payload(seed=42, mode="full", keep_layers=None, n_batches=3):
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        batches.append({
            "x": rng.normal(size=(8, 10)).tolist(),
            "y": rng.integers(0, 4, size=8).tolist(),
        })
    payload = {"seed": seed, "batches": batches, "mode": mode,
               "hidden_sizes": [16, 16, 16, 16], "keep_prob": 0.5,
               "learning_rate": 0.01}
    if keep_layers is not None:
        payload["keep_layers"] = keep_layers
    return payload


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_train_full_endpoint():
    resp = client.post("/train", json=_payload(mode="full"))
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["losses"]) == 3
    assert len(body["final_weights"]) == 5
    assert body["recompute_count"] == 0
    assert body["peak_activation_bytes"] > 0


def test_train_checkpoint_endpoint():
    resp = client.post("/train", json=_payload(mode="checkpoint", keep_layers=[2]))
    assert resp.status_code == 200
    body = resp.json()
    assert body["recompute_count"] == 3 * 4  # 3 批，每批重算 4 个未留存层


def test_compare_endpoint_reports_equality_and_savings():
    resp = client.post("/train/compare", json={
        **{k: v for k, v in _payload().items() if k != "mode"},
        "keep_layers": [2],
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["losses_bitwise_equal"] is True
    assert body["weights_bitwise_equal"] is True
    assert body["peak_bytes_saved"] > 0
    assert body["extra_recomputations"] == 3 * 4


def test_validation_error_returns_400():
    bad = _payload(mode="checkpoint", keep_layers=[99])
    resp = client.post("/train", json=bad)
    assert resp.status_code == 400


def _fallback_payload():
    # 与 test_model 中的确定性回退场景保持同一组种子/数据约定
    rng = np.random.default_rng(318 + 100)
    batches = []
    for i in range(3):
        scale = 1e39 if i == 2 else 1.0
        batches.append({
            "x": (rng.normal(size=(8, 4)) * scale).tolist(),
            "y": rng.integers(0, 3, size=8).tolist(),
        })
    return {
        "seed": 318,
        "batches": batches,
        "mode": "full",
        "float32_compute": True,
        "hidden_sizes": [2, 4, 4, 4],
        "num_classes": 3,
        "keep_prob": 0.25,
        "learning_rate": 0.01,
    }


def test_train_float32_normal_run_reports_empty_fallback():
    payload = _payload(mode="full")
    payload["float32_compute"] = True
    resp = client.post("/train", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback_batches"] == []
    assert len(body["losses"]) == 3
    assert body["peak_activation_bytes"] > 0


def test_train_float32_fallback_lists_batch_and_succeeds():
    resp = client.post("/train", json=_fallback_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback_batches"] == [3]
    assert all(np.isfinite(body["losses"]))


def test_train_float32_double_failure_returns_422_with_batch_number():
    # 常量 1e308 是 JSON 安全的有限值，但两层矩阵乘后 float64 也必溢出
    payload = {
        "seed": 318,
        "batches": [
            {"x": np.ones((8, 4)).tolist(),
             "y": np.zeros(8, dtype=int).tolist()},
            {"x": (np.ones((8, 4)) * 1e308).tolist(),
             "y": np.zeros(8, dtype=int).tolist()},
        ],
        "mode": "full",
        "float32_compute": True,
        "hidden_sizes": [2, 4, 4, 4],
        "num_classes": 3,
        "keep_prob": 0.25,
        "learning_rate": 0.01,
    }
    resp = client.post("/train", json=payload)
    assert resp.status_code == 422
    assert "第 2 批" in resp.json()["detail"]


def test_float32_with_checkpoint_mode_returns_400():
    payload = _payload(mode="checkpoint", keep_layers=[2])
    payload["float32_compute"] = True
    resp = client.post("/train", json=payload)
    assert resp.status_code == 400


def test_compare_endpoint_unchanged_default_float64():
    resp = client.post("/train/compare", json={
        **{k: v for k, v in _payload().items() if k != "mode"},
        "keep_layers": [2],
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["losses_bitwise_equal"] is True
    assert body["weights_bitwise_equal"] is True
    # compare 不接受 float32 选项，两条路径都没有回退
    assert body["full"]["fallback_batches"] == []
    assert body["checkpoint"]["fallback_batches"] == []
