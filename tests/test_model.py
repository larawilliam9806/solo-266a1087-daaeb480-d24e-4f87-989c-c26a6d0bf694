"""训练引擎的单元测试。"""

import numpy as np
import pytest

from app.model import (
    NUM_WEIGHT_LAYERS,
    NonFiniteResultError,
    _draw_mask,
    train,
)
from app.memory import MemoryTracker
import app.model as model_mod


# 种子 318 下，第 3 批的第一层 dropout 掩码整层为 0（见 test 内断言）。
# 大输入在 float32 中产生 inf 后 inf*0=NaN，在 float64 中有限值*0=0，
# 因此该批 float32 尝试必失败、float64 重跑必成功。
FALLBACK_SEED = 318
FALLBACK_HIDDEN = [2, 4, 4, 4]
FALLBACK_KEEP_PROB = 0.25


def _fallback_batches(n_batches=3, big_batch_index=2, scale_big=1e39,
                      batch_size=8, input_dim=4, num_classes=3):
    rng = np.random.default_rng(100 + FALLBACK_SEED)
    batches = []
    for i in range(n_batches):
        scale = scale_big if i == big_batch_index else 1.0
        batches.append({
            "x": rng.normal(size=(batch_size, input_dim)) * scale,
            "y": rng.integers(0, num_classes, size=batch_size),
        })
    return batches, num_classes


def _assert_first_layer_mask_all_zero(seed, n_batches, batch_index):
    layer_sizes = [4, *FALLBACK_HIDDEN, 3]
    rng = np.random.default_rng(seed)
    for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        rng.normal(scale=np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
    target = None
    for i in range(n_batches):
        masks = [_draw_mask(rng, (8, layer_sizes[l]), FALLBACK_KEEP_PROB)
                 for l in range(1, NUM_WEIGHT_LAYERS)]
        if i == batch_index:
            target = masks[0]
    assert np.all(target == 0.0)


def _make_batches(seed=0, n_batches=4, batch_size=8, input_dim=10, num_classes=5):
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        x = rng.normal(size=(batch_size, input_dim))
        y = rng.integers(0, num_classes, size=batch_size)
        batches.append({"x": x, "y": y})
    return batches, num_classes


@pytest.fixture
def batches_and_classes():
    return _make_batches()


def test_full_and_checkpoint_losses_and_weights_match(batches_and_classes):
    batches, num_classes = batches_and_classes
    common = dict(
        batches=batches, seed=123, hidden_sizes=[16, 16, 16, 16],
        num_classes=num_classes, keep_prob=0.6, learning_rate=0.05,
    )
    full = train(mode="full", keep_layers=None, **common)
    ckpt = train(mode="checkpoint", keep_layers=[2], **common)

    assert np.array_equal(np.asarray(full.losses), np.asarray(ckpt.losses))
    assert len(full.weights) == NUM_WEIGHT_LAYERS
    for p1, p2 in zip(full.weights, ckpt.weights):
        assert np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))
        assert np.array_equal(np.asarray(p1["b"]), np.asarray(p2["b"]))


@pytest.mark.parametrize("keep", [[], [1], [3], [5], [1, 3], [2, 4], [1, 2, 3, 4, 5]])
def test_checkpoint_matches_full_for_all_keep_choices(batches_and_classes, keep):
    batches, num_classes = batches_and_classes
    common = dict(
        batches=batches, seed=7, hidden_sizes=[12, 10, 10, 8],
        num_classes=num_classes, keep_prob=0.5, learning_rate=0.01,
    )
    full = train(mode="full", keep_layers=None, **common)
    ckpt = train(mode="checkpoint", keep_layers=keep, **common)
    assert np.array_equal(np.asarray(full.losses), np.asarray(ckpt.losses))
    for p1, p2 in zip(full.weights, ckpt.weights):
        assert np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))
        assert np.array_equal(np.asarray(p1["b"]), np.asarray(p2["b"]))


def test_recompute_count_per_layer_execution(batches_and_classes):
    batches, num_classes = batches_and_classes
    common = dict(
        batches=batches, seed=11, hidden_sizes=[16, 16, 16, 16],
        num_classes=num_classes, keep_prob=0.5, learning_rate=0.01,
    )
    # 全留存模式从不重算
    full = train(mode="full", keep_layers=None, **common)
    assert full.recompute_count == 0

    # 每批：权重层共 5 个，留存层自身不重算，其余每层恰好重算一次
    n_batches = len(batches)
    cases = {
        (): 5,                 # 一个都不留：5 层全部从输入重算
        (5,): 4,               # 只留输出层：重算 1..4
        (2,): 4,               # 留第 2 层：段 (0,2] 重算层1 + 段 (2,4]+层5 重算3层
        (1, 3): 3,             # 留存 1、3：未留存层 2、4、5 各重算一次
        (1, 2, 3, 4): 1,       # 只重算输出层
        (1, 2, 3, 4, 5): 0,    # 全部留存：无重算
    }
    for keep, per_batch in cases.items():
        res = train(mode="checkpoint", keep_layers=list(keep), **common)
        assert res.recompute_count == per_batch * n_batches, keep


def test_recompute_does_not_change_rng_sequence():
    # 两批数据：第二批的 dropout 掩码序列不得受第一批是否重算影响
    batches, num_classes = _make_batches(seed=3, n_batches=2, batch_size=6)
    common = dict(
        batches=batches, seed=99, hidden_sizes=[8, 8, 8, 8],
        num_classes=num_classes, keep_prob=0.5, learning_rate=0.01,
    )
    full = train(mode="full", keep_layers=None, **common)
    ckpt_none = train(mode="checkpoint", keep_layers=[], **common)
    ckpt_mid = train(mode="checkpoint", keep_layers=[2, 4], **common)

    # 同种子 => 权重更新完全一致，间接证明掩码序列一致
    for res in (ckpt_none, ckpt_mid):
        for p1, p2 in zip(full.weights, res.weights):
            assert np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))

    # 直接核对：重算路径不允许多抽任何随机数。
    # 用计数器包装 Generator：两种模式对 RNG 的调用次数与参数必须完全一致。
    from unittest.mock import MagicMock

    def counting_rng(seed):
        real = np.random.default_rng(seed)
        calls = {"normal": 0, "binomial": 0}
        wrapped = MagicMock(wraps=real)

        def fake_normal(*args, **kwargs):
            calls["normal"] += 1
            return real.normal(*args, **kwargs)

        def fake_binomial(*args, **kwargs):
            calls["binomial"] += 1
            return real.binomial(*args, **kwargs)

        wrapped.normal.side_effect = fake_normal
        wrapped.binomial.side_effect = fake_binomial
        return wrapped, calls

    import app.model as model_mod

    orig_default = np.random.default_rng
    try:
        rng_full, calls_full = counting_rng(99)
        rng_ckpt, calls_ckpt = counting_rng(99)
        np.random.default_rng = lambda seed: rng_full
        train(mode="full", keep_layers=None, **common)
        np.random.default_rng = lambda seed: rng_ckpt
        train(mode="checkpoint", keep_layers=[], **common)
    finally:
        np.random.default_rng = orig_default

    # 初始化 normal 调用 + 每批 4 次掩码 binomial，两种模式必须一致
    assert calls_full == calls_ckpt
    assert calls_full == {"normal": 5, "binomial": 2 * 4}


def test_peak_bytes_full_mode_matches_expected_formula(batches_and_classes):
    batches, num_classes = batches_and_classes
    sizes = [16, 16, 16, 16]
    res = train(
        batches=batches, seed=4, mode="full", keep_layers=None,
        hidden_sizes=sizes, num_classes=num_classes, keep_prob=0.5,
        learning_rate=0.01,
    )
    b = batches[0]["x"].shape[0]
    dims = [batches[0]["x"].shape[1], *sizes, num_classes]
    # 峰值出现在前向结束：a0..a4 + z1..z5 + m1..m4
    expected = b * 8 * (
        sum(dims[:-1])                # a0..a4
        + sum(dims[1:])               # z1..z5
        + sum(dims[1:-1])             # m1..m4
    )
    assert res.peak_bytes == expected
    assert res.peak_bytes > 0


def test_checkpoint_peak_not_greater_than_full(batches_and_classes):
    batches, num_classes = batches_and_classes
    common = dict(
        batches=batches, seed=5, hidden_sizes=[16, 16, 16, 16],
        num_classes=num_classes, keep_prob=0.5, learning_rate=0.01,
    )
    full = train(mode="full", keep_layers=None, **common)
    ckpt = train(mode="checkpoint", keep_layers=[2], **common)
    assert ckpt.peak_bytes < full.peak_bytes

    # 不留任何层时，重算暂存的存在使其峰值仍可能接近全留存
    ckpt_none = train(mode="checkpoint", keep_layers=[], **common)
    assert ckpt_none.peak_bytes <= full.peak_bytes


def test_memory_tracker_accounting():
    tr = MemoryTracker()
    a = np.ones((4, 3), dtype=np.float64)
    b = np.ones((4, 2), dtype=np.float64)
    tr.allocate("a", a)
    assert tr.current_bytes == 96
    tr.allocate("b", b)
    assert tr.current_bytes == 160
    assert tr.peak_bytes == 160
    tr.free("a")
    assert tr.current_bytes == 64
    assert tr.peak_bytes == 160  # 峰值不回落
    tr.reset_batch()
    assert tr.current_bytes == 0


def test_deterministic_runs_are_identical(batches_and_classes):
    batches, num_classes = batches_and_classes
    common = dict(
        batches=batches, seed=21, hidden_sizes=[10, 10, 10, 10],
        num_classes=num_classes, keep_prob=0.7, learning_rate=0.02,
    )
    r1 = train(mode="checkpoint", keep_layers=[3], **common)
    r2 = train(mode="checkpoint", keep_layers=[3], **common)
    assert r1.losses == r2.losses
    assert r1.peak_bytes == r2.peak_bytes
    assert r1.recompute_count == r2.recompute_count


def test_invalid_inputs_raise(batches_and_classes):
    batches, num_classes = batches_and_classes
    with pytest.raises(ValueError):
        train(batches=batches, seed=1, mode="checkpoint", keep_layers=[9],
              hidden_sizes=[16, 16, 16, 16], num_classes=num_classes,
              keep_prob=0.5, learning_rate=0.01)
    with pytest.raises(ValueError):
        train(batches=batches, seed=1, mode="bad", keep_layers=None,
              hidden_sizes=[16, 16, 16, 16], num_classes=num_classes,
              keep_prob=0.5, learning_rate=0.01)
    with pytest.raises(ValueError):
        train(batches=batches, seed=1, mode="full", keep_layers=None,
              hidden_sizes=[16, 16], num_classes=num_classes,
              keep_prob=0.5, learning_rate=0.01)


def test_losses_are_finite_and_decreasing_on_easy_task():
    # 线性可分玩具任务：两种模式损失都应整体下降
    rng = np.random.default_rng(0)
    n, d, c = 64, 6, 3
    centers = rng.normal(size=(c, d)) * 3
    xs, ys = [], []
    for _ in range(4):
        idx = rng.integers(0, c, size=n)
        xs.append(centers[idx] + rng.normal(scale=0.3, size=(n, d)))
        ys.append(idx)
    batches = [{"x": x, "y": y} for x, y in zip(xs, ys)]
    common = dict(batches=batches, seed=2, hidden_sizes=[32, 32, 32, 32],
                  num_classes=c, keep_prob=1.0, learning_rate=0.1)
    full = train(mode="full", keep_layers=None, **common)
    ckpt = train(mode="checkpoint", keep_layers=[2], **common)
    for res in (full, ckpt):
        assert all(np.isfinite(res.losses))
        assert res.losses[-1] < res.losses[0]


# --------------------------------------------------------------------------- #
# float32 试跑与非有限值回退
# --------------------------------------------------------------------------- #
def _f32_common(seed=0, **overrides):
    common = dict(
        seed=seed, hidden_sizes=[16, 16, 16, 16], num_classes=5,
        keep_prob=0.5, learning_rate=0.01,
    )
    common.update(overrides)
    return common


def test_float32_runs_without_fallback_on_normal_inputs():
    batches, num_classes = _make_batches(seed=1, n_batches=4)
    res = train(batches=batches, mode="full", keep_layers=None,
                float32_compute=True, **_f32_common(num_classes=num_classes))
    assert res.fallback_batches == []
    assert all(np.isfinite(res.losses))
    assert len(res.weights) == NUM_WEIGHT_LAYERS
    # 权重始终以 float64 保存
    for p in res.weights:
        assert np.asarray(p["W"]).dtype == np.float64
        assert np.asarray(p["b"]).dtype == np.float64


def test_float32_peak_bytes_are_half_of_float64():
    batches, num_classes = _make_batches(seed=2, n_batches=2)
    common = _f32_common(seed=2, num_classes=num_classes)
    f32 = train(batches=batches, mode="full", keep_layers=None,
                float32_compute=True, **common)
    f64 = train(batches=batches, mode="full", keep_layers=None,
                float32_compute=False, **common)
    assert f32.peak_bytes * 2 == f64.peak_bytes
    # 按公式核对：a0..a4 + z1..z5 + m1..m4，每元素 4 字节
    b = batches[0]["x"].shape[0]
    dims = [batches[0]["x"].shape[1], 16, 16, 16, 16, num_classes]
    expected = b * 4 * (sum(dims[:-1]) + sum(dims[1:]) + sum(dims[1:-1]))
    assert f32.peak_bytes == expected


def test_float32_checkpoint_combo_rejected():
    batches, num_classes = _make_batches(seed=3)
    with pytest.raises(ValueError):
        train(batches=batches, mode="checkpoint", keep_layers=[2],
              float32_compute=True, **_f32_common(num_classes=num_classes))


def test_float32_fallback_reruns_batch_in_float64_and_lists_batch():
    batches, num_classes = _fallback_batches()
    _assert_first_layer_mask_all_zero(FALLBACK_SEED, len(batches), 2)
    common = dict(seed=FALLBACK_SEED, hidden_sizes=FALLBACK_HIDDEN,
                  num_classes=num_classes, keep_prob=FALLBACK_KEEP_PROB,
                  learning_rate=0.01)
    res = train(batches=batches, mode="full", keep_layers=None,
                float32_compute=True, **common)
    assert res.fallback_batches == [3]
    assert all(np.isfinite(res.losses))
    for p in res.weights:
        assert np.all(np.isfinite(np.asarray(p["W"])))
        assert np.all(np.isfinite(np.asarray(p["b"])))


def test_failed_float32_attempt_counts_toward_peak_bytes():
    batches, num_classes = _fallback_batches()
    common = dict(seed=FALLBACK_SEED, hidden_sizes=FALLBACK_HIDDEN,
                  num_classes=num_classes, keep_prob=FALLBACK_KEEP_PROB,
                  learning_rate=0.01)
    res_fb = train(batches=batches, mode="full", keep_layers=None,
                   float32_compute=True, **common)
    res_f64 = train(batches=batches, mode="full", keep_layers=None,
                    float32_compute=False, **common)
    # 回退批的 float64 重跑峰值高于失败的 float32 尝试，最终峰值等于纯 f64
    assert res_fb.peak_bytes == res_f64.peak_bytes
    # 失败尝试自身（float32）的峰值也确实被记录过：成功批只有 f32 峰值，
    # 若失败尝试未计入，整体峰值会停留在更小的 f32 数值上
    f32_only = train(
        batches=[batches[0], batches[1]], mode="full", keep_layers=None,
        float32_compute=True, **common,
    )
    assert f32_only.peak_bytes < res_fb.peak_bytes


def test_all_fallback_is_bitwise_equal_to_pure_float64():
    # 强制每批 float32 尝试判定为非有限 => 每批都以 float64 重跑，
    # 同种子同输入下结果必须与默认 float64 路径按位一致
    batches, num_classes = _fallback_batches()
    common = dict(seed=FALLBACK_SEED, hidden_sizes=FALLBACK_HIDDEN,
                  num_classes=num_classes, keep_prob=FALLBACK_KEEP_PROB,
                  learning_rate=0.01)
    orig = model_mod._run_full_attempt

    def force_fail(X, y, params64, masks64, tracker, compute_dtype,
                   learning_rate):
        loss, grads, finite = orig(X, y, params64, masks64, tracker,
                                   compute_dtype, learning_rate)
        if compute_dtype == np.float32:
            return loss, grads, False
        return loss, grads, finite

    model_mod._run_full_attempt = force_fail
    try:
        forced = train(batches=batches, mode="full", keep_layers=None,
                       float32_compute=True, **common)
    finally:
        model_mod._run_full_attempt = orig
    pure = train(batches=batches, mode="full", keep_layers=None,
                 float32_compute=False, **common)
    assert forced.fallback_batches == [1, 2, 3]
    assert forced.losses == pure.losses
    for p1, p2 in zip(forced.weights, pure.weights):
        assert np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))
        assert np.array_equal(np.asarray(p1["b"]), np.asarray(p2["b"]))


def test_fallback_does_not_change_rng_mask_sequence():
    from unittest.mock import MagicMock

    batches, num_classes = _fallback_batches()
    common = dict(seed=FALLBACK_SEED, hidden_sizes=FALLBACK_HIDDEN,
                  num_classes=num_classes, keep_prob=FALLBACK_KEEP_PROB,
                  learning_rate=0.01)

    def run_with_counting_rng(force_fail):
        real = np.random.default_rng(common["seed"])
        calls = {"normal": 0, "binomial": 0}
        wrapped = MagicMock(wraps=real)

        def fake_normal(*a, **k):
            calls["normal"] += 1
            return real.normal(*a, **k)

        def fake_binomial(*a, **k):
            calls["binomial"] += 1
            return real.binomial(*a, **k)

        wrapped.normal.side_effect = fake_normal
        wrapped.binomial.side_effect = fake_binomial
        orig_rng = np.random.default_rng
        orig_attempt = model_mod._run_full_attempt
        np.random.default_rng = lambda seed: wrapped
        if force_fail:
            def ff(X, y, p64, m64, tr, compute_dtype, learning_rate):
                loss, grads, finite = orig_attempt(
                    X, y, p64, m64, tr, compute_dtype, learning_rate)
                if compute_dtype == np.float32:
                    return loss, grads, False
                return loss, grads, finite
            model_mod._run_full_attempt = ff
        try:
            res = train(batches=batches, mode="full", keep_layers=None,
                        float32_compute=True, **common)
        finally:
            np.random.default_rng = orig_rng
            model_mod._run_full_attempt = orig_attempt
        return res, calls

    ok_res, ok_calls = run_with_counting_rng(False)
    fb_res, fb_calls = run_with_counting_rng(True)
    # 初始化 5 次 normal + 每批 4 次掩码 binomial；回退不允许多抽任何随机数
    assert ok_calls == fb_calls == {"normal": 5, "binomial": len(batches) * 4}
    assert ok_res.fallback_batches == [3]
    assert fb_res.fallback_batches == [1, 2, 3]


def test_float64_rerun_still_nonfinite_raises_with_batch_number():
    # 常量 1e308 为有限输入，但两层矩阵乘后 float64 也必溢出
    bad = [
        {"x": np.ones((8, 4)), "y": np.zeros(8, dtype=int)},
        {"x": np.ones((8, 4)) * 1e308, "y": np.zeros(8, dtype=int)},
    ]
    common = dict(seed=FALLBACK_SEED, hidden_sizes=FALLBACK_HIDDEN,
                  num_classes=3, keep_prob=FALLBACK_KEEP_PROB,
                  learning_rate=0.01)
    with pytest.raises(NonFiniteResultError, match="第 2 批"):
        train(batches=bad, mode="full", keep_layers=None,
              float32_compute=True, **common)
