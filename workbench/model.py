"""线性发电预测模型:归一化、单步参数更新、评分。

所有计算使用纯 Python float,保证跨进程结果可精确比对。
"""

FEATURES = ["ghi", "temp", "humidity", "wind", "cloud"]
FEATURE_SCALE = {
    "ghi": 1000.0,
    "temp": 50.0,
    "humidity": 100.0,
    "wind": 20.0,
    "cloud": 1.0,
}
CLOUD_FEATURE = "cloud"


def enabled_features(cloud_enabled):
    if cloud_enabled:
        return list(FEATURES)
    return [f for f in FEATURES if f != CLOUD_FEATURE]


def normalize(feature_map, features):
    return [feature_map[f] / FEATURE_SCALE[f] for f in features]


def predict(w, b, x):
    acc = b
    for wi, xi in zip(w, x):
        acc += wi * xi
    return acc


def shard_gradient(samples, w, b, features):
    """对一批样本求梯度分量之和(不取平均),供聚合方合并。"""
    grad_w = [0.0] * len(features)
    grad_b = 0.0
    n = 0
    for s in samples:
        x = normalize(s["features"], features)
        err = predict(w, b, x) - s["target"]
        for i, xi in enumerate(x):
            grad_w[i] += err * xi
        grad_b += err
        n += 1
    return grad_w, grad_b, n


def apply_shards(shard_results, w, b, lr):
    """把若干分片的梯度之和合并成一步参数更新(全批量梯度下降)。"""
    total_w = [0.0] * len(w)
    total_b = 0.0
    total_n = 0
    for grad_w, grad_b, n in shard_results:
        for i, gi in enumerate(grad_w):
            total_w[i] += gi
        total_b += grad_b
        total_n += n
    if total_n == 0:
        return list(w), b
    factor = 2.0 * lr / total_n
    new_w = [wi - factor * gi for wi, gi in zip(w, total_w)]
    new_b = b - factor * total_b
    return new_w, new_b


def gradient_step(samples, w, b, lr, features):
    """集中式单步更新:仅使用传入的(有效)样本。"""
    return apply_shards([shard_gradient(samples, w, b, features)], w, b, lr)


def rmse(samples, w, b, features):
    if not samples:
        return None
    acc = 0.0
    n = 0
    for s in samples:
        err = predict(w, b, normalize(s["features"], features)) - s["target"]
        acc += err * err
        n += 1
    return (acc / n) ** 0.5


def r_squared(samples, w, b, features):
    if not samples:
        return None
    mean_y = sum(s["target"] for s in samples) / len(samples)
    ss_res = 0.0
    ss_tot = 0.0
    for s in samples:
        err = predict(w, b, normalize(s["features"], features)) - s["target"]
        ss_res += err * err
        d = s["target"] - mean_y
        ss_tot += d * d
    if ss_tot == 0.0:
        return 1.0
    return 1.0 - ss_res / ss_tot


def init_params(features):
    return [0.0] * len(features), 0.0
