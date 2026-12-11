"""历史回放校对与批量推演性能基准。

回放:对 20 天记录,分别用
  A) "批量方案":把 4 个屋顶 x 当天情景 x 24 小时打成请求,同一版本模型批量推理;
  B) "逐站方案":每个屋顶单独推理再合成;
两张班表都用同一套热学仿真求购电量与最高库温,与电表/温度计记录比对。
"""

import multiprocessing as mp
import time

from . import coldstore
from .history import load_dataset as load_history
from .inference import ModelBundle, predict_individual
from .samples import load_dataset as load_samples
from .train import Trainer


def canonical_bundle():
    """与历史数据生成时同版本的模型。"""
    trainer = Trainer(load_samples())
    for _ in range(40):
        trainer.train_round()
    return ModelBundle.from_trainer(trainer)


def replay_day_batch(bundle, day, assignment=None):
    """批量方案:多屋顶同一情景打成一个批次推理。"""
    scenario = day["scenario"]
    stations = [{"id": r, "cloud_valid": True} for r in day["roofs"]]
    predictions, requests = coldstore.predict_batch(
        bundle, stations, n_shards=4, assignment=assignment,
        scenario_names=[scenario])
    pv = coldstore.aggregate_pv(predictions, day["roofs"],
                                scenario_names=[scenario])[scenario]
    summary = coldstore.evaluate_with_pv(
        {scenario: pv}, day["start"], day["duration"], day["load_kwh"],
        ambient_by_scenario={scenario: day["ambient_c"]},
        scenario_probs={scenario: 1.0})
    return summary, predictions, requests


def replay_day_individual(bundle, day, requests):
    """逐站方案:每个屋顶逐条单独推理,再按同一口径聚合仿真。"""
    scenario = day["scenario"]
    predictions = predict_individual(bundle, requests)
    pv = coldstore.aggregate_pv(predictions, day["roofs"],
                                scenario_names=[scenario])[scenario]
    summary = coldstore.evaluate_with_pv(
        {scenario: pv}, day["start"], day["duration"], day["load_kwh"],
        ambient_by_scenario={scenario: day["ambient_c"]},
        scenario_probs={scenario: 1.0})
    return summary


def replay_all(dataset=None, bundle=None):
    """回放 20 天,返回逐日偏差、汇总偏差与分区挪动一致性。"""
    if dataset is None:
        dataset = load_history()
    if bundle is None:
        bundle = canonical_bundle()
    rows = []
    moved_assignment = {"ST-01": 1, "ST-02": 0, "ST-03": 3, "ST-04": 2}
    for day in dataset["days"]:
        day_view = dict(day, roofs=dataset["meta"]["roofs"])
        batch, predictions, requests = replay_day_batch(bundle, day_view)
        individual = replay_day_individual(bundle, day_view, requests)
        moved, _, _ = replay_day_batch(bundle, day_view,
                                       assignment=moved_assignment)
        meter_total = day["meter_total_kwh"]
        meter_max_t = day["max_temp_c"]
        rows.append({
            "day": day["day"],
            "scenario": day["scenario"],
            "batch_purchase_kwh": batch["expected_purchase_kwh"],
            "individual_purchase_kwh": individual["expected_purchase_kwh"],
            "meter_purchase_kwh": meter_total,
            "batch_vs_individual_kwh": abs(batch["expected_purchase_kwh"]
                                           - individual["expected_purchase_kwh"]),
            "batch_vs_meter_kwh": abs(batch["expected_purchase_kwh"]
                                      - meter_total),
            "moved_vs_batch_kwh": abs(moved["expected_purchase_kwh"]
                                      - batch["expected_purchase_kwh"]),
            "batch_max_temp_c": batch["worst_max_temp_c"],
            "individual_max_temp_c": individual["worst_max_temp_c"],
            "meter_max_temp_c": meter_max_t,
            "temp_diff_c": abs(batch["worst_max_temp_c"]
                               - individual["worst_max_temp_c"]),
            "temp_vs_meter_c": abs(batch["worst_max_temp_c"] - meter_max_t),
        })
    return {"rows": rows, "summary": _summarize(rows)}


def _summarize(rows):
    n = len(rows)
    purchase_vs_individual = max(r["batch_vs_individual_kwh"] for r in rows)
    purchase_vs_meter = max(r["batch_vs_meter_kwh"] for r in rows)
    temp_vs_individual = max(r["temp_diff_c"] for r in rows)
    temp_vs_meter = max(r["temp_vs_meter_c"] for r in rows)
    moved = max(r["moved_vs_batch_kwh"] for r in rows)
    return {
        "n_days": n,
        "max_batch_vs_individual_purchase_kwh": purchase_vs_individual,
        "max_batch_vs_meter_purchase_kwh": purchase_vs_meter,
        "max_temp_vs_individual_c": temp_vs_individual,
        "max_temp_vs_meter_c": temp_vs_meter,
        "max_moved_partition_vs_batch_kwh": moved,
    }


# ---- 批量推演性能基准 ------------------------------------------------------

def _replay_chunk(args):
    bundle, days, chunk = args
    out = []
    for idx in chunk:
        day = days[idx]
        day_view = dict(day, roofs=ROOF_IDS)
        summary, _, _ = replay_day_batch(bundle, day_view)
        out.append(summary["expected_purchase_kwh"])
    return out


ROOF_IDS = ["ST-01", "ST-02", "ST-03", "ST-04"]


def batch_replay_timing(n_schedules=300, n_workers=4, bundle=None,
                        dataset=None):
    """重放 n_schedules 张班表(循环取历史日),返回墙钟耗时。"""
    if dataset is None:
        dataset = load_history()
    if bundle is None:
        bundle = canonical_bundle()
    days = dataset["days"]
    indices = [i % len(days) for i in range(n_schedules)]
    chunk_size = (len(indices) + n_workers - 1) // n_workers
    chunks = [indices[i:i + chunk_size]
              for i in range(0, len(indices), chunk_size)]
    start = time.perf_counter()
    if n_workers > 1 and len(chunks) > 1:
        with mp.Pool(processes=n_workers) as pool:
            pool.map(_replay_chunk, [(bundle, days, c) for c in chunks])
    else:
        _replay_chunk((bundle, days, indices))
    return time.perf_counter() - start
