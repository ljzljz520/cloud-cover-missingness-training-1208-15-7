"""阴天场景回放:三种情形分开演示,恢复序列两次发布参考对照。"""

from . import model
from .federated import compare_one_step, make_eval_grid
from .samples import CASES, load_dataset
from .train import Trainer
from .validity import Timeline

LR = 0.4


def _batch_at(trainer, step, cloud_enabled=True):
    return trainer.valid_batch(step, cloud_enabled)


def _publication(trainer, step, eval_grid, tag):
    """在指定步的全局有效批次上发布一次'双进程 vs 集中式'对照。"""
    batch = _batch_at(trainer, step, cloud_enabled=True)
    features = model.enabled_features(cloud_enabled=True)
    w, b = model.init_params(features)
    result = compare_one_step(batch, w, b, LR, features, eval_grid)
    result["tag"] = tag
    result["step"] = step
    result["batch_stations"] = sorted({o["station"] for o in batch})
    return result


def replay_case(dataset, case):
    """分开回放三种情形之一,返回事件流水与对照结果。"""
    timeline = Timeline(dataset["events"])
    trainer = Trainer(dataset)
    spec = CASES[case]
    station = spec["station"]
    steps = spec["steps"]
    eval_grid = make_eval_grid()

    timeline_rows = []
    for step in steps:
        obs = [o for o in dataset["observations"]
               if o["step"] == step and o["station"] == station]
        valid = [o for o in obs if timeline.sample_valid(
            o, step, model.FEATURES, True)]
        fields = timeline.station_fields(
            station, step, model.FEATURES, cloud_enabled=True)
        timeline_rows.append({
            "step": step,
            "station": station,
            "arrived": len(obs),
            "accepted": len(valid),
            "delivered_status": [o["field_status"] for o in obs[:3]],
            "fields": fields,
        })

    publication = None
    if case in ("true_zero_cloud", "missing_cloud"):
        pub_step = steps[-1] if case == "missing_cloud" else steps[0]
        publication = _publication(trainer, pub_step, eval_grid, case)
    else:
        publication = _publication(trainer, steps[0], eval_grid, case)

    return {
        "case": case,
        "station": station,
        "timeline": timeline_rows,
        "publication": publication,
    }


def replay_recovery_sequence(dataset=None):
    """停报 -> 缓存重发 -> 真实零云到报 -> 约定生效步,两次发布参考对照。"""
    if dataset is None:
        dataset = load_dataset()
    timeline = Timeline(dataset["events"])
    trainer = Trainer(dataset)
    eval_grid = make_eval_grid()
    effective = dataset["meta"]["cloud_recovery_effective_step"]

    pub_stoppage = _publication(trainer, 5, eval_grid, "stoppage@5")
    pub_stoppage_repub = _publication(trainer, 5, eval_grid,
                                      "stoppage@5-republished")
    pub_recovery = _publication(trainer, effective, eval_grid,
                                "recovery@%d" % effective)

    zero_leak_guard = {
        "stoppage_batch_has_station": "ST-02" in pub_stoppage["batch_stations"],
        "stoppage_republish_identical":
            pub_stoppage["federated"] == pub_stoppage_repub["federated"],
    }

    holdout_trajectory = []
    for r in range(10):
        step = trainer.train_round()
        holdout_trajectory.append({
            "round": r,
            "step": step,
            "st02_holdout_rmse": trainer.scores["holdout"]["ST-02"],
            "st02_uses_full_model": timeline.field_valid("ST-02", "cloud", step),
        })

    return {
        "effective_step": effective,
        "publications": [pub_stoppage, pub_stoppage_repub, pub_recovery],
        "zero_leak_guard": zero_leak_guard,
        "holdout_trajectory": holdout_trajectory,
    }
