"""双进程单步参数更新与集中式参考对照。"""

import multiprocessing as mp

from . import model


def _worker(args):
    samples, w, b, features = args
    return model.shard_gradient(samples, w, b, features)


def split_shards(samples, n_shards):
    half = (len(samples) + n_shards - 1) // n_shards
    return [samples[i:i + half] for i in range(0, len(samples), half)]


class TwoProcessStepper:
    """常驻双进程,反复执行单步更新,避免每轮重建进程。"""

    def __init__(self):
        self._pool = mp.Pool(processes=2)

    def step(self, samples, w, b, lr, features):
        shards = split_shards(samples, 2)
        args = [(shard, w, b, features) for shard in shards]
        results = self._pool.map(_worker, args)
        return model.apply_shards(results, w, b, lr)

    def close(self):
        self._pool.close()
        self._pool.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def federated_one_step(samples, w, b, lr, features):
    """双进程各算一个分片的梯度分量,聚合后走一步参数更新。"""
    with TwoProcessStepper() as stepper:
        return stepper.step(samples, w, b, lr, features)


def centralized_one_step(samples, w, b, lr, features):
    """参考对照:仅拿有效样本集中算一步。"""
    return model.gradient_step(samples, w, b, lr, features)


def make_eval_grid(n_per=5):
    """固定的评估特征网格,用于比较两个模型的预测输出。"""
    grid = []
    vals = [i / (n_per - 1) for i in range(n_per)]
    for g in vals:
        for c in vals:
            grid.append({
                "ghi": 1000.0 * g,
                "temp": 50.0 * (0.2 + 0.6 * g),
                "humidity": 100.0 * (0.9 - 0.5 * g),
                "wind": 20.0 * (0.1 + 0.3 * c),
                "cloud": c,
            })
    return grid


def max_prediction_diff(w1, b1, w2, b2, eval_features, features):
    diff = 0.0
    for feats in eval_features:
        x = model.normalize(feats, features)
        d = abs(model.predict(w1, b1, x) - model.predict(w2, b2, x))
        if d > diff:
            diff = d
    return diff


def compare_one_step(samples, w, b, lr, features, eval_features=None):
    """发布一次对照:双进程单步 vs 集中式有效样本单步,返回最大预测差。"""
    if eval_features is None:
        eval_features = make_eval_grid()
    fw, fb = federated_one_step(samples, w, b, lr, features)
    cw, cb = centralized_one_step(samples, w, b, lr, features)
    diff = max_prediction_diff(fw, fb, cw, cb, eval_features, features)
    return {
        "max_diff": diff,
        "n_samples": len(samples),
        "federated": {"w": fw, "b": fb},
        "centralized": {"w": cw, "b": cb},
    }
