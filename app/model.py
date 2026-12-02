"""小型全连接网络的训练试跑引擎（纯 NumPy 实现）。

网络结构
--------
输入 -> [全连接 -> ReLU -> Dropout] x 4 -> 全连接 -> Softmax 交叉熵

* 共 5 个权重层（编号 1..5），层 1..4 为隐藏层（ReLU + Dropout），
  层 5 为输出层（logits + softmax 交叉熵）。
* Dropout 采用 inverted dropout：训练时掩码取值为 0/keep_prob。

两种激活留存模式
----------------
``full``：保留前向全部激活（含各层预激活 z、激活 a）和全部 dropout 掩码。
``checkpoint``：只保留输入与调用方指定层的反传前向状态（输出 a_l 与预激活
z_l；输出层留存物即 logits），掩码仍在首次前向时一次性生成并整批保留；反传某
未留存层缺少所需激活时，从前面最近的留存层输出开始重算，重算的临时激活只在
当前段内存活，段末立即释放。留存层自身不参与重算。

float32 试跑（仅 ``full`` 模式，``float32_compute=True``）
---------------------------------------------------------
* 权重主副本始终为 float64，SGD 更新也始终在 float64 下进行；每次尝试把权重、
  输入与掩码转成 float32 工作副本后再做前向与反传，梯度转回 float64。
* 前向结果（tracker 登记的全部激活/掩码/输入）、损失、梯度或候选权重一旦出现
  非有限值，本次尝试作废：释放本尝试的全部张量（其字节峰值已计入），用**本批
  开始时的权重快照**与**同一组 dropout 掩码**以 float64 重跑本批。
* 每批只采用成功那次尝试的损失与权重更新；掩码在每批开始时只抽样一次，重跑
  复用同一掩码、不重新抽样，因此无论是否回退都不改变后续批次的掩码序列。
* float64 重跑仍出现非有限值时抛出 :class:`NonFiniteResultError`，消息含批号。

随机数约定（保证两种模式逐步一致）
----------------------------------
* 同一个 ``numpy.random.Generator`` 负责权重初始化与所有 dropout 掩码抽样；
* 掩码只在每批首次前向时按层顺序抽取一次，重算复用已生成的掩码、**不**再
  抽样，因此重算不会改变后续批次使用的随机序列。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .memory import MemoryTracker

NUM_HIDDEN_LAYERS = 4
NUM_WEIGHT_LAYERS = 5  # 4 个隐藏层 + 1 个输出层


class NonFiniteResultError(RuntimeError):
    """float32 尝试出现非有限值，且 float64 重跑仍出现非有限值。"""


@dataclass
class TrainResult:
    losses: list[float]
    weights: list[dict]
    peak_bytes: int
    recompute_count: int
    layer_sizes: list[int]
    fallback_batches: list[int]


def _init_params(layer_sizes: list[int], rng: np.random.Generator):
    """He 正态初始化权重，偏置置零。"""
    params = []
    for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(loc=0.0, scale=np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
        b = np.zeros(fan_out, dtype=np.float64)
        params.append({"W": W, "b": b})
    return params


def _softmax_cross_entropy(logits: np.ndarray, y: np.ndarray):
    """返回 (平均交叉熵损失, dL/dlogits)。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    batch = logits.shape[0]
    loss = float(-np.log(probs[np.arange(batch), y]).mean())
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(batch), y] = 1.0
    dlogits = (probs - one_hot) / batch
    return loss, dlogits


def _draw_mask(rng: np.random.Generator, shape: tuple[int, int], keep_prob: float) -> np.ndarray:
    return rng.binomial(n=1, p=keep_prob, size=shape).astype(np.float64) / keep_prob


def train(
    batches: list[dict],
    seed: int,
    mode: str,
    keep_layers: Optional[list[int]],
    hidden_sizes: list[int],
    num_classes: Optional[int],
    keep_prob: float,
    learning_rate: float,
    float32_compute: bool = False,
) -> TrainResult:
    if mode not in ("full", "checkpoint"):
        raise ValueError("mode 必须是 'full' 或 'checkpoint'")
    if float32_compute and mode != "full":
        raise ValueError("float32_compute 仅支持 full 模式")
    if len(hidden_sizes) != NUM_HIDDEN_LAYERS:
        raise ValueError(f"hidden_sizes 长度必须为 {NUM_HIDDEN_LAYERS}")
    if not 0.0 < keep_prob <= 1.0:
        raise ValueError("keep_prob 必须位于 (0, 1]")
    if not batches:
        raise ValueError("batches 不能为空")

    keep_set = set(keep_layers or [])
    invalid = [k for k in keep_set if not 1 <= k <= NUM_WEIGHT_LAYERS]
    if invalid:
        raise ValueError(f"keep_layers 层号必须在 1..{NUM_WEIGHT_LAYERS}，收到 {invalid}")

    first_x = np.asarray(batches[0]["x"], dtype=np.float64)
    if first_x.ndim != 2:
        raise ValueError("每个批次的 x 必须是二维数组")
    input_dim = first_x.shape[1]
    if num_classes is None:
        num_classes = int(max(int(np.asarray(b["y"]).max()) for b in batches)) + 1

    layer_sizes = [input_dim, *hidden_sizes, num_classes]
    rng = np.random.default_rng(seed)
    params = _init_params(layer_sizes, rng)
    tracker = MemoryTracker()
    recompute_count = 0
    losses: list[float] = []
    fallback_batches: list[int] = []

    for batch_index, batch in enumerate(batches):
        X = np.asarray(batch["x"], dtype=np.float64)
        y = np.asarray(batch["y"], dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != input_dim:
            raise ValueError("批次 x 维度不一致或不是二维数组")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("批次 y 必须与 x 行数相同的一维标签数组")
        if y.min() < 0 or y.max() >= num_classes:
            raise ValueError(f"标签必须落在 [0, {num_classes - 1}]")

        # 掩码按层顺序一次性抽取（始终为 float64），所有尝试/重跑复用同一份，
        # 绝不重新抽样，因此回退不会改变后续批次的掩码序列。
        masks64 = [
            _draw_mask(rng, (X.shape[0], layer_sizes[l]), keep_prob)
            for l in range(1, NUM_WEIGHT_LAYERS)
        ]
        if not float32_compute:
            masks = [tracker.allocate(f"m{l}", m) for l, m in enumerate(masks64, start=1)]
            if mode == "full":
                loss, grads = _full_batch(X, y, params, masks, tracker)
            else:
                loss, grads, batch_recompute = _checkpoint_batch(
                    X, y, params, masks, keep_set, tracker
                )
                recompute_count += batch_recompute

            losses.append(loss)
            _apply_sgd(params, grads, learning_rate)
            tracker.reset_batch()  # 批次末释放全部遗留激活/掩码
            continue

        # ---- float32 试跑路径（仅 full 模式）----
        # 快照本批开始时的 float64 权重，供非有限值回退重跑使用
        snapshot = [{"W": p["W"].copy(), "b": p["b"].copy()} for p in params]

        loss, grads, finite = _run_full_attempt(
            X, y, params, masks64, tracker, compute_dtype=np.float32,
            learning_rate=learning_rate,
        )
        if finite:
            losses.append(loss)
            _apply_sgd(params, grads, learning_rate)
            tracker.reset_batch()
            continue

        # 非有限值：作废本次尝试，释放其全部张量（峰值已计入），回退重跑
        tracker.reset_batch()
        fallback_batches.append(batch_index + 1)  # 对外使用从 1 开始的批号
        params[:] = [{"W": s["W"].copy(), "b": s["b"].copy()} for s in snapshot]
        # 同一组掩码、本批开始时的权重，以 float64 重跑；掩码仍只复用、不重抽
        loss, grads, finite = _run_full_attempt(
            X, y, params, masks64, tracker, compute_dtype=np.float64,
            learning_rate=learning_rate,
        )
        if not finite:
            raise NonFiniteResultError(
                f"第 {batch_index + 1} 批在 float32 前向/反传出现非有限值，"
                "以 float64 重跑后仍存在非有限值"
            )
        losses.append(loss)
        _apply_sgd(params, grads, learning_rate)
        tracker.reset_batch()  # 批次末释放全部遗留激活/掩码

    return TrainResult(
        losses=losses,
        weights=[{"W": p["W"].tolist(), "b": p["b"].tolist()} for p in params],
        peak_bytes=tracker.peak_bytes,
        recompute_count=recompute_count,
        layer_sizes=layer_sizes,
        fallback_batches=fallback_batches,
    )


def _apply_sgd(params: list[dict], grads: list[dict], learning_rate: float) -> None:
    """float64 SGD 更新：权重主副本始终以 float64 参与更新。"""
    for layer, grad in zip(params, grads):
        layer["W"] = layer["W"] - learning_rate * np.asarray(grad["W"], dtype=np.float64)
        layer["b"] = layer["b"] - learning_rate * np.asarray(grad["b"], dtype=np.float64)


def _run_full_attempt(
    X: np.ndarray,
    y: np.ndarray,
    params64: list[dict],
    masks64: list[np.ndarray],
    tracker: MemoryTracker,
    compute_dtype: np.dtype,
    learning_rate: float,
):
    """以指定精度跑一次 full 模式前向/反传，并检查全部产出是否有限。

    权重主副本（float64）不被原地修改：``compute_dtype`` 为 float32 时先制作
    float32 工作副本，梯度在返回前转回 float64，由调用方执行 float64 SGD。
    返回 (loss, float64 梯度, 是否全部有限)。
    """
    work_params = [
        {
            "W": np.asarray(p["W"], dtype=compute_dtype),
            "b": np.asarray(p["b"], dtype=compute_dtype),
        }
        for p in params64
    ]
    work_masks = [
        tracker.allocate(f"m{l}", np.asarray(m, dtype=compute_dtype))
        for l, m in enumerate(masks64, start=1)
    ]
    # 非有限值由下方显式检查并回退处理，尝试内部（含 softmax/对数）不抛告警
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        loss, grads = _full_batch(
            np.asarray(X, dtype=compute_dtype), y, work_params, work_masks, tracker
        )

    if not np.isfinite(loss):
        return loss, grads, False
    # 前向结果：本尝试登记在 tracker 的全部激活/掩码（含输入）
    if any(not np.all(np.isfinite(arr)) for arr in tracker._alive.values()):
        return loss, grads, False
    # 梯度（工作精度）与 float64 候选权重
    for layer, grad in zip(work_params, grads):
        if not (np.all(np.isfinite(grad["W"])) and np.all(np.isfinite(grad["b"]))):
            return loss, grads, False
    grads64 = [
        {"W": np.asarray(g["W"], dtype=np.float64),
         "b": np.asarray(g["b"], dtype=np.float64)}
        for g in grads
    ]
    for layer, grad in zip(params64, grads64):
        candidate_W = layer["W"] - learning_rate * grad["W"]
        candidate_b = layer["b"] - learning_rate * grad["b"]
        if not (np.all(np.isfinite(candidate_W)) and np.all(np.isfinite(candidate_b))):
            return loss, grads64, False
    return loss, grads64, True


# --------------------------------------------------------------------------- #
# 模式一：保留全部激活
# --------------------------------------------------------------------------- #
def _full_batch(X, y, params, masks, tracker: MemoryTracker):
    a_prev = tracker.allocate("a0", X)
    pre_activations: list[np.ndarray] = []
    activations: list[np.ndarray] = []
    dtype = X.dtype

    for l in range(1, NUM_WEIGHT_LAYERS):
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(f"z{l}", np.empty((X.shape[0], W.shape[1]), dtype=dtype))
        np.matmul(a_prev, W, out=z)
        z += b
        a = tracker.allocate(f"a{l}", np.empty_like(z))
        np.maximum(z, 0.0, out=a)
        a *= masks[l - 1]
        pre_activations.append(z)
        activations.append(a)
        a_prev = a

    # 输出层：logits 即 z5
    W5, b5 = params[-1]["W"], params[-1]["b"]
    logits = tracker.allocate(
        f"z{NUM_WEIGHT_LAYERS}",
        np.empty((X.shape[0], W5.shape[1]), dtype=dtype),
    )
    np.matmul(a_prev, W5, out=logits)
    logits += b5

    loss, delta = _softmax_cross_entropy(logits, y)

    grads: list[dict] = [None] * NUM_WEIGHT_LAYERS
    # 输出层反传
    grads[-1] = {"W": a_prev.T @ delta, "b": delta.sum(axis=0)}
    grad_a_prev = delta @ W5.T

    # 隐藏层反传 l=4..1
    for l in range(NUM_WEIGHT_LAYERS - 1, 0, -1):
        z = pre_activations[l - 1]
        input_a = activations[l - 2] if l > 1 else tracker._alive["a0"]
        delta = grad_a_prev * masks[l - 1]
        delta = delta * (z > 0)
        grads[l - 1] = {"W": input_a.T @ delta, "b": delta.sum(axis=0)}
        if l > 1:
            grad_a_prev = delta @ params[l - 1]["W"].T

    return loss, grads


# --------------------------------------------------------------------------- #
# 模式二：只保留指定层输出，缺失激活按段重算
# --------------------------------------------------------------------------- #
def _recompute_segment(X, start, top, params, masks, tracker):
    """从留存层 a_start 重算 start+1..top 中的未留存层，临时激活登记到 tracker。

    返回 (scratch_z, scratch_a, 重算层数)。start 与 top 都是留存层，其 z/a 直接
    引用长期留存数组；段内若全部为留存层则零分配、零重算。临时数组命名为
    ``rc_z{l}`` / ``rc_a{l}``。
    """
    scratch_z: dict[int, np.ndarray] = {}
    scratch_a: dict[int, np.ndarray] = {}
    scratch_a[start] = tracker._alive[f"a{start}"]
    if start > 0:
        scratch_z[start] = tracker._alive[f"z{start}"]
    count = 0
    a_cur = scratch_a[start]

    for l in range(start + 1, top + 1):
        if f"a{l}" in tracker._alive:
            # 留存层：直接引用长期留存的 a_l / z_l，不执行、不分配
            scratch_a[l] = tracker._alive[f"a{l}"]
            scratch_z[l] = tracker._alive[f"z{l}"]
            a_cur = scratch_a[l]
            continue

        count += 1
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(
            f"rc_z{l}", np.empty((X.shape[0], W.shape[1]), dtype=np.float64)
        )
        np.matmul(a_cur, W, out=z)
        z += b
        scratch_z[l] = z
        if l == NUM_WEIGHT_LAYERS:
            a_cur = z  # 输出层激活即 logits
        else:
            a = tracker.allocate(f"rc_a{l}", np.empty_like(z))
            np.maximum(z, 0.0, out=a)
            a *= masks[l - 1]
            a_cur = a
        scratch_a[l] = a_cur

    return scratch_z, scratch_a, count


def _backward_segment(top, start, scratch_z, scratch_a, masks, params, y, tracker,
                      carried_grad_a):
    """段内自顶向下反传，段末释放全部重算暂存。返回 dL/da_start。"""
    grad_a = carried_grad_a
    grads: dict[int, dict] = {}
    for l in range(top, start, -1):
        if l == NUM_WEIGHT_LAYERS:
            _, delta = _softmax_cross_entropy(scratch_a[l], y)
        else:
            delta = grad_a * masks[l - 1]
            delta = delta * (scratch_z[l] > 0)
        grads[l - 1] = {
            "W": scratch_a[l - 1].T @ delta,
            "b": delta.sum(axis=0),
        }
        grad_a = delta @ params[l - 1]["W"].T
        # 只释放重算暂存；留存层的 a/z（原名 a{l}/z{l}）不在释放范围
        tracker.free(f"rc_z{l}")
        if f"rc_a{l}" in tracker._alive:
            tracker.free(f"rc_a{l}")
    return grad_a, grads


def _checkpoint_batch(X, y, params, masks, keep_set: set[int], tracker: MemoryTracker):
    """前向只留存指定层输出（含其预激活 z，供反传直接使用）；反传按段重算。

    返回 (loss, grads, 本批重算次数)。

    留存与重算语义
    --------------
    * 输入 a0 始终留存；keep_layers 中的层长期保留输出 a_l 与预激活 z_l
      （输出层 5 的 a5 即 logits），因此留存层自身**不**需要重算。
    * 反传按留存边界分段，段 (start, top] 的两端都是留存层；段内未留存层
      从最近的留存层 a_start 开始重算，重算临时激活只在当前段存活，段末释放。
    * 重算次数按「每执行一层计一次」：每个未留存层每批恰好重算一次，
      故每批重算次数 = 权重层数 5 − 留存层数；重算复用已抽取的掩码，不抽新随机数。
    """
    # ---- 前向：只长期保留输入 a0 与 keep_layers 指定层的 a/z ----
    a_prev = tracker.allocate("a0", X)

    for l in range(1, NUM_WEIGHT_LAYERS):
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(f"z{l}", np.empty((X.shape[0], W.shape[1]), dtype=np.float64))
        np.matmul(a_prev, W, out=z)
        z += b
        a = tracker.allocate(f"a{l}", np.empty_like(z))
        np.maximum(z, 0.0, out=a)
        a *= masks[l - 1]
        if l not in keep_set:
            # 未留存层：预激活立即释放（反传时从最近留存层重算）
            tracker.free(f"z{l}")
        # 上一层输出若未被要求留存（输入 a0 始终留存），则释放
        if l - 1 > 0 and (l - 1) not in keep_set:
            tracker.free(f"a{l - 1}")
        a_prev = a

    W5, b5 = params[-1]["W"], params[-1]["b"]
    logits = tracker.allocate("z5", np.empty((X.shape[0], W5.shape[1]), dtype=np.float64))
    np.matmul(a_prev, W5, out=logits)
    logits += b5

    output_kept = NUM_WEIGHT_LAYERS in keep_set
    if output_kept:
        # 改以 a5 为名长期保留 logits（同一数组改名登记）
        tracker.free("z5")
        tracker.allocate("a5", logits)
        loss, delta5 = _softmax_cross_entropy(logits, y)
    else:
        tracker.free("z5")
        loss = None
        delta5 = None

    if NUM_WEIGHT_LAYERS - 1 not in keep_set:
        tracker.free(f"a{NUM_WEIGHT_LAYERS - 1}")

    # ---- 反传：段边界为 0、留存隐藏层、4（去重排序），自顶向下 ----
    last_hidden = NUM_WEIGHT_LAYERS - 1
    boundaries = sorted({0, *(k for k in keep_set if k <= last_hidden), last_hidden})
    grads: list[dict] = [None] * NUM_WEIGHT_LAYERS
    recompute_count = 0
    carried: Optional[np.ndarray] = None  # dL / da_top

    for seg_idx in range(len(boundaries) - 1, 0, -1):
        start = boundaries[seg_idx - 1]  # 留存层（a_start 长期保留）
        top = boundaries[seg_idx]        # 段顶层号（<= 4，留存层）

        # 重算段内未留存隐藏层 start+1 .. top（top 的 z/a 走留存引用，不计重算）
        scratch_z, scratch_a, seg_count = _recompute_segment(
            X, start, top, params, masks, tracker
        )
        recompute_count += seg_count

        if top == last_hidden:
            if output_kept:
                # 层 5 已留存：W5 的输入 a4 从重算暂存/留存取
                grads[NUM_WEIGHT_LAYERS - 1] = {
                    "W": scratch_a[last_hidden].T @ delta5,
                    "b": delta5.sum(axis=0),
                }
                carried = delta5 @ params[-1]["W"].T
            else:
                # 层 5 未留存：重算层 5 取得 logits，同份暂存内算 loss 与输出梯度
                recompute_count += 1
                z5 = tracker.allocate(
                    "rc_z5",
                    np.empty((X.shape[0], params[-1]["W"].shape[1]), dtype=np.float64),
                )
                np.matmul(scratch_a[last_hidden], params[-1]["W"], out=z5)
                z5 += params[-1]["b"]
                loss, delta5 = _softmax_cross_entropy(z5, y)
                grads[NUM_WEIGHT_LAYERS - 1] = {
                    "W": scratch_a[last_hidden].T @ delta5,
                    "b": delta5.sum(axis=0),
                }
                tracker.free("rc_z5")
                carried = delta5 @ params[-1]["W"].T

        carried, seg_grads = _backward_segment(
            top, start, scratch_z, scratch_a, masks, params, y, tracker, carried
        )
        for idx, grad in seg_grads.items():
            grads[idx] = grad

    assert loss is not None
    assert all(g is not None for g in grads)
    return loss, grads, recompute_count
