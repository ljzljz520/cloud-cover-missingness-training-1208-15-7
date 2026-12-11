"""批量推理:同一版本模型,把多屋顶 x 多天气情景打成请求分区一起推。

核心约束是分区无关性:某条请求用哪个模型只由 (电站, 时段) 的云量有效性决定,
与它被分到哪个分区无关。因此把云量缺报的电站挪到另一个分区,逐条预测结果保持
逐位一致,按班表汇总的预计购电量也就不会漂移。
"""

import hashlib
import multiprocessing as mp

from . import model


class ModelBundle:
    """一次训练产出的全特征/无云量两套参数,带版本号便于核对同一版本模型。"""

    def __init__(self, full_w, full_b, free_w, free_b):
        self.full_features = model.enabled_features(cloud_enabled=True)
        self.free_features = model.enabled_features(cloud_enabled=False)
        self.full_w = list(full_w)
        self.full_b = full_b
        self.free_w = list(free_w)
        self.free_b = free_b
        self.version = self._fingerprint()

    @classmethod
    def from_trainer(cls, trainer):
        return cls(trainer.full_w, trainer.full_b,
                   trainer.free_w, trainer.free_b)

    def params_for(self, cloud_valid):
        """云量有效才用全特征模型,否则回退无云量模型(与训练期判定一致)。"""
        if cloud_valid:
            return self.full_w, self.full_b, self.full_features
        return self.free_w, self.free_b, self.free_features

    def predict(self, features, cloud_valid):
        w, b, feats = self.params_for(cloud_valid)
        return model.predict(w, b, model.normalize(features, feats))

    def _fingerprint(self):
        h = hashlib.sha256()
        for name, values in (("fw", self.full_w), ("fb", [self.full_b]),
                             ("nw", self.free_w), ("nb", [self.free_b])):
            h.update(name.encode("ascii"))
            for v in values:
                h.update(repr(float(v)).encode("ascii"))
        return h.hexdigest()[:16]


def _request_key(req):
    return req["key"]


def _predict_shard(args):
    bundle, requests = args
    return [(req["key"], bundle.predict(req["features"], req["cloud_valid"]))
            for req in requests]


def predict_individual(bundle, requests):
    """参考路径:逐条请求单独预测,不做任何分区。"""
    return {req["key"]: bundle.predict(req["features"], req["cloud_valid"])
            for req in requests}


def _shard_requests(requests, n_shards, assignment):
    """按电站分配到各分区;同一电站的所有请求始终落在同一分区。"""
    n_shards = max(1, int(n_shards))
    if assignment is None:
        assignment = {}
    buckets = [[] for _ in range(n_shards)]
    fallback_cursor = {}
    for req in requests:
        station = req.get("station")
        shard = assignment.get(station)
        if shard is None:
            # 未显式分配的电站按出现顺序均摊,保证确定性。
            shard = fallback_cursor.setdefault(station, len(fallback_cursor))
        buckets[shard % n_shards].append(req)
    return buckets


def predict_sharded(bundle, requests, n_shards=4, assignment=None,
                    use_processes=False):
    """分区批量预测,返回 key -> 预测值;分区方式不影响结果。"""
    buckets = _shard_requests(requests, n_shards, assignment)
    buckets = [b for b in buckets if b]
    if use_processes and len(buckets) > 1:
        payloads = [(bundle, bucket) for bucket in buckets]
        with mp.Pool(processes=min(n_shards, len(buckets))) as pool:
            shard_results = pool.map(_predict_shard, payloads)
    else:
        shard_results = [_predict_shard((bundle, b)) for b in buckets]
    out = {}
    for pairs in shard_results:
        for key, value in pairs:
            out[key] = value
    return out


def max_key_diff(a, b):
    """逐 key 比较两组预测的最大绝对差(用于等价性证明)。"""
    if set(a) != set(b):
        raise ValueError("两套预测的 key 集合不一致")
    diff = 0.0
    for key in a:
        d = abs(a[key] - b[key])
        if d > diff:
            diff = d
    return diff
