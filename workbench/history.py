"""20 天历史记录:同一天既有电表购电、又有库内温度计读数,用于回放校对。

记录是确定性合成的,但物理口径与线上完全一致:
  - 每个屋顶每小时的出力 = 同一版本模型对当天天气特征的预测;
  - 库内温度 = 与 coldstore 相同的热学模型,用当天逐小时实测气温推进;
  - 电表读数 = 逐小时 max(0, 制冷用电 - 各屋顶出力) 累加。
回放时用与线上相同的批量推理 + 仿真重算,即可两种方案互相校对。
"""

import json
import os

from . import coldstore
from .samples import load_dataset as load_observations
from .train import Trainer

N_DAYS = 20
HOURS = coldstore.HOURS
ROOF_IDS = ["ST-01", "ST-02", "ST-03", "ST-04"]
SEED = 20261211
CANONICAL_ROUNDS = 40

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "historical_days.json")


def canonical_bundle():
    """固定训练 40 轮得到的同一版本模型(数据集确定,结果确定)。"""
    from .inference import ModelBundle
    trainer = Trainer(load_observations())
    for _ in range(CANONICAL_ROUNDS):
        trainer.train_round()
    return ModelBundle.from_trainer(trainer)


def _window_active(start, duration, hour):
    return coldstore._window_active(start, duration, hour)


def _day_specs(day_no):
    """确定性地给出每天的出班与天气,不依赖随机数状态。"""
    starts = [2, 4, 6, 8, 9, 10, 12, 14, 16, 18, 20, 22]
    durations = [4, 6, 8]
    loads = [160.0, 180.0, 200.0, 220.0, 240.0]
    scenario_cycle = ["sunny", "sunny", "cloudy", "rain", "sunny",
                      "cloudy", "sunny", "sunny", "cloudy", "rain",
                      "sunny", "cloudy", "sunny", "sunny", "cloudy",
                      "sunny", "rain", "sunny", "cloudy", "sunny"]
    scenario = scenario_cycle[day_no % len(scenario_cycle)]
    start = starts[(day_no * 5 + 3) % len(starts)]
    duration = durations[day_no % len(durations)]
    load = loads[(day_no * 3) % len(loads)]
    ambient_noise = [((day_no * 7 + h * 13) % 11 - 5) * 0.09
                     for h in range(HOURS)]
    return scenario, start, duration, load, ambient_noise


def build(bundle):
    days = []
    for day_no in range(N_DAYS):
        scenario, start, duration, load, noise = _day_specs(day_no)
        stations = [{"id": r, "cloud_valid": True} for r in ROOF_IDS]
        predictions, _ = coldstore.predict_batch(bundle, stations,
                                                 scenario_names=[scenario])
        pv = coldstore.aggregate_pv(predictions, ROOF_IDS,
                                    scenario_names=[scenario])[scenario]
        ambient = [coldstore.ambient_temp(scenario, h) + noise[h]
                   for h in range(HOURS)]
        per = coldstore.simulate_store(start, duration, load,
                                       {scenario: pv},
                                       ambient_by_scenario={scenario: ambient})
        result = per[scenario]
        power = load / duration
        meter = [max(0.0, (power if _window_active(start, duration, h)
                           else 0.0) - pv[h]) for h in range(HOURS)]
        # 电表/温度计带有微小确定性测量噪声,使回放是真实校对而非恒等比对。
        meter_noise = [((day_no * 5 + h * 3) % 7 - 3) * 0.004
                       for h in range(HOURS)]
        temp_noise = [((day_no * 11 + h * 5) % 9 - 4) * 0.006
                      for h in range(HOURS)]
        meter_recorded = [round(m + n, 6) for m, n in zip(meter, meter_noise)]
        temp_recorded = [round(t + n, 6)
                         for t, n in zip(result["temps"], temp_noise)]
        days.append({
            "day": day_no,
            "scenario": scenario,
            "start": start,
            "duration": duration,
            "load_kwh": load,
            "ambient_c": [round(a, 6) for a in ambient],
            "roof_pv_kw": [round(v, 6) for v in pv],
            "meter_purchase_kwh": meter_recorded,
            "thermometer_c": temp_recorded,
            "meter_total_kwh": round(sum(meter_recorded), 6),
            "max_temp_c": round(max(temp_recorded), 6),
        })
    return {
        "meta": {
            "scenario": "historical_replay",
            "seed": SEED,
            "n_days": N_DAYS,
            "hours": HOURS,
            "roofs": ROOF_IDS,
            "store": coldstore.STORE,
            "pv_scale": coldstore.PV_SCALE,
            "model_version": bundle.version,
            "canonical_rounds": CANONICAL_ROUNDS,
        },
        "days": days,
    }


def ensure_dataset(path=DATA_PATH):
    if not os.path.exists(path):
        bundle = canonical_bundle()
        payload = build(bundle)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
    return path


def load_dataset(path=DATA_PATH):
    ensure_dataset(path)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


if __name__ == "__main__":
    print("written:", ensure_dataset())
