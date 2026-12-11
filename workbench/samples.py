"""阴天场景观测样本:确定性生成 + 加载。

四个电站:
  ST-01 真实零云量(第 2-3 步 cloud=0.0,状态 ok)
  ST-02 云量缺报 -> 同通道重发昨日缓存 -> 真实零云到报(约定第 7 步生效)
  ST-03 第 5 步整站撤回(第 5 步仍有一条迟到报文,必须被排除)
  ST-04 正常对照
"""

import json
import os
import random

SEED = 20261211
STATIONS = ["ST-01", "ST-02", "ST-03", "ST-04"]
N_STEPS = 12
TRAIN_STEPS = list(range(0, 10))
HOLDOUT_STEPS = [10, 11]
CLOUD_RECOVERY_EFFECTIVE_STEP = 7

EVENTS = [
    {"step": 4, "station": "ST-02", "field": "cloud", "event": "missing"},
    {"step": 5, "station": "ST-02", "field": "cloud", "event": "stale"},
    {"step": 6, "station": "ST-02", "field": "cloud", "event": "recovered",
     "effective_step": CLOUD_RECOVERY_EFFECTIVE_STEP},
    {"step": 5, "station": "ST-03", "event": "withdrawn"},
]

CASES = {
    "true_zero_cloud": {"station": "ST-01", "steps": [2, 3]},
    "missing_cloud": {"station": "ST-02", "steps": [4, 5, 6]},
    "station_withdrawal": {"station": "ST-03", "steps": [5]},
}

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "cloudy_samples.json")


def _cloud_for(station, step, rng):
    if station == "ST-01" and step in (2, 3):
        return 0.0
    if station == "ST-02" and step >= 6:
        return 0.0
    return round(rng.uniform(0.55, 0.95), 4)


def _target(g, t, h, w, c, rng):
    y = 150.0 + 900.0 * g + 120.0 * t - 60.0 * h + 80.0 * w - 350.0 * c
    return round(y + rng.gauss(0.0, 2.5), 6)


def generate(obs_per_step=30):
    rng = random.Random(SEED)
    observations = []
    for step in range(N_STEPS):
        stale_cache = {}
        for station in STATIONS:
            if station == "ST-03" and step > 5:
                continue
            if station == "ST-03" and step == 5:
                n_obs = 1  # 撤回后的迟到报文
            else:
                n_obs = obs_per_step
            for _ in range(n_obs):
                cloud = _cloud_for(station, step, rng)
                status = {}
                if station == "ST-02":
                    if step == 4:
                        cloud, status["cloud"] = None, "missing"
                        stale_cache[station] = None
                    elif step == 5:
                        cloud, status["cloud"] = 0.7831, "stale"
                    elif step == 6:
                        status["cloud"] = "pending"
                if station == "ST-03" and step == 5:
                    status["station"] = "withdrawn"
                ghi = round(950.0 * (1.0 - 0.75 * (cloud or 0.0))
                            + rng.uniform(-25, 25), 3)
                temp = round(rng.uniform(8.0, 24.0), 3)
                humidity = round(rng.uniform(55.0, 95.0), 3)
                wind = round(rng.uniform(0.5, 8.0), 3)
                feats = {"ghi": ghi, "temp": temp, "humidity": humidity,
                         "wind": wind, "cloud": cloud}
                target = _target(ghi / 1000.0, temp / 50.0, humidity / 100.0,
                                 wind / 20.0, cloud or 0.0, rng)
                observations.append({
                    "step": step, "station": station, "features": feats,
                    "field_status": status, "target": target,
                })
    return {
        "meta": {
            "scenario": "cloudy",
            "seed": SEED,
            "stations": STATIONS,
            "features": ["ghi", "temp", "humidity", "wind", "cloud"],
            "n_steps": N_STEPS,
            "train_steps": TRAIN_STEPS,
            "holdout_steps": HOLDOUT_STEPS,
            "cloud_recovery_effective_step": CLOUD_RECOVERY_EFFECTIVE_STEP,
            "obs_per_step": obs_per_step,
        },
        "events": EVENTS,
        "cases": CASES,
        "observations": observations,
    }


def ensure_dataset(path=DATA_PATH, obs_per_step=30):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(generate(obs_per_step), fh, ensure_ascii=False, indent=1)
    return path


def load_dataset(path=DATA_PATH):
    if not os.path.exists(path):
        return generate()
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def observations_at(dataset, step):
    return [o for o in dataset["observations"] if o["step"] == step]


if __name__ == "__main__":
    path = ensure_dataset()
    print("written:", path)
