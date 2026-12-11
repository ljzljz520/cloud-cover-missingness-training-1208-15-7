"""冷库次日预冷排班:热学仿真、情景聚合、推荐与历史回放校对。

预测电量口径:
  每个小时的外购电量 = max(0, 制冷用电 - 屋顶光伏出力)。
  多个屋顶、多个天气情景先由同一版本模型批量预测,再按固定站点顺序聚合,
  因此把某座电站挪到别的推理分区也不改变逐条预测,班表购电量不会漂移。
"""

import math

from .inference import predict_individual, predict_sharded

HOURS = 24
PV_SCALE = 0.02          # 模型输出 -> kW
SOLAR_SHAPE_START = 6.0  # 日出
SOLAR_SHAPE_SPAN = 12.0  # 日照跨度

# 次日天气情景及其先验概率。ghi 系数、云量、昼夜温度按情景给出。
SCENARIOS = {
    "sunny": {"prob": 0.45, "ghi_factor": 0.88, "cloud": 0.10,
              "temp_night": 15.0, "temp_day": 29.0},
    "cloudy": {"prob": 0.35, "ghi_factor": 0.55, "cloud": 0.55,
               "temp_night": 16.0, "temp_day": 25.0},
    "rain": {"prob": 0.20, "ghi_factor": 0.22, "cloud": 0.90,
             "temp_night": 17.0, "temp_day": 21.0},
}

# 每个屋顶(电站)的朝向/遮挡系数,决定同一情景下的相对出力。
ROOF_FACTORS = {"ST-01": 1.00, "ST-02": 0.92, "ST-03": 0.84, "ST-04": 1.08}

# 冷库热学参数(kW、kWh/K、无量纲)。
STORE = {
    "C": 60.0,         # 等效热容 kWh/K
    "UA": 0.80,        # 围护结构传热 kW/K
    "Q_INT": 1.6,      # 内部热负荷 kW
    "COP": 2.8,        # 制冷能效
    "T0": 3.0,         # 初始库温 °C
    "T_LIMIT": 7.0,    # 允许的最高库温 °C
}

DEFAULT_LOAD_KWH = 180.0
DEFAULT_DURATION = 6


def solar_shape(hour):
    x = (hour - SOLAR_SHAPE_START) / SOLAR_SHAPE_SPAN
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return math.sin(math.pi * x)


def hour_weather(scenario, roof_id, hour, jitter=0.0):
    """给定情景与屋顶,产出该小时的天气特征(用于批量预测)。"""
    spec = SCENARIOS[scenario]
    shape = solar_shape(hour)
    roof = ROOF_FACTORS.get(roof_id, 1.0)
    ghi = 950.0 * shape * spec["ghi_factor"] * roof * (1.0 + jitter)
    temp = spec["temp_night"] + (spec["temp_day"] - spec["temp_night"]) * shape
    humidity = 88.0 - 22.0 * shape
    wind = 1.2 + 3.0 * shape
    return {"ghi": ghi, "temp": temp, "humidity": humidity,
            "wind": wind, "cloud": spec["cloud"]}


def ambient_temp(scenario, hour):
    spec = SCENARIOS[scenario]
    shape = solar_shape(hour)
    return spec["temp_night"] + (spec["temp_day"] - spec["temp_night"]) * shape


def build_requests(stations, scenario_names=None):
    """把(生效电站 x 天气情景 x 小时)铺成一份批量预测请求。"""
    scenarios = scenario_names or list(SCENARIOS)
    requests = []
    for st in stations:
        sid = st["id"]
        for scenario in scenarios:
            for hour in range(HOURS):
                requests.append({
                    "key": (sid, scenario, hour),
                    "station": sid,
                    "features": hour_weather(scenario, sid, hour),
                    "cloud_valid": bool(st["cloud_valid"]),
                })
    return requests


def predict_batch(bundle, stations, n_shards=4, assignment=None,
                  use_processes=False, scenario_names=None):
    """批量预测,返回 (预测表, 请求表)。预测表 key = (电站, 情景, 小时)。"""
    requests = build_requests(stations, scenario_names)
    predictions = predict_sharded(bundle, requests, n_shards=n_shards,
                                  assignment=assignment,
                                  use_processes=use_processes)
    return predictions, requests


def aggregate_pv(predictions, station_ids, scenario_names=None):
    """按固定顺序把各屋顶出力聚合成逐情景逐小时的屋顶总出力(kW)。

    固定顺序 + 先逐站夹紧负值再累加,使分片方式不影响浮点求和次序。
    """
    scenarios = scenario_names or list(SCENARIOS)
    totals = {scenario: [0.0] * HOURS for scenario in scenarios}
    for sid in station_ids:
        for scenario in scenarios:
            row = totals[scenario]
            for hour in range(HOURS):
                value = predictions[(sid, scenario, hour)] * PV_SCALE
                if value < 0.0:
                    value = 0.0
                row[hour] += value
    return totals


def _window_active(start, duration, hour):
    end = start + duration
    if end <= HOURS:
        return start <= hour < end
    return hour >= start or hour < end - HOURS


def simulate_store(start, duration, load_kwh, pv_by_scenario, store=None,
                   ambient_by_scenario=None):
    """对每个情景仿真 24 小时,返回分情景购电量、逐小时库温。

    ambient_by_scenario 缺省时用预置情景的昼夜温度曲线;历史回放会传入
    当天的实测逐小时气温,使热学仿真贴合真实记录。
    """
    store = dict(STORE if store is None else store)
    power = load_kwh / duration
    per_scenario = {}
    for scenario, pv in pv_by_scenario.items():
        ambient = ambient_by_scenario.get(scenario) \
            if ambient_by_scenario is not None else None
        temp = store["T0"]
        purchase = 0.0
        temps = []
        for hour in range(HOURS):
            cool_kw = power if _window_active(start, duration, hour) else 0.0
            purchase += max(0.0, cool_kw - pv[hour])
            ambient_c = (ambient[hour]
                         if ambient is not None and hour < len(ambient)
                         else ambient_temp(scenario, hour))
            gain = (store["UA"] * (ambient_c - temp)
                    + store["Q_INT"]
                    - store["COP"] * cool_kw)
            temp += gain / store["C"]
            temps.append(temp)
        per_scenario[scenario] = {"purchase_kwh": purchase,
                                  "max_temp_c": max(temps),
                                  "temps": temps}
    return per_scenario


def summarize(per_scenario, t_limit=None, scenario_probs=None):
    """把分情景结果汇成:情景概率加权的预计购电 + 最不利库温。"""
    limit = STORE["T_LIMIT"] if t_limit is None else t_limit
    if scenario_probs is None:
        scenario_probs = {sc: spec["prob"] for sc, spec in SCENARIOS.items()}
    expected = 0.0
    worst = None
    detail = {}
    for scenario, result in per_scenario.items():
        prob = scenario_probs.get(scenario, 1.0)
        expected += prob * result["purchase_kwh"]
        worst = result["max_temp_c"] if worst is None \
            else max(worst, result["max_temp_c"])
        detail[scenario] = {
            "prob": prob,
            "purchase_kwh": result["purchase_kwh"],
            "max_temp_c": result["max_temp_c"],
        }
    return {
        "expected_purchase_kwh": expected,
        "worst_max_temp_c": worst,
        "feasible": worst <= limit,
        "t_limit": limit,
        "scenarios": detail,
    }


def evaluate_with_pv(pv_by_scenario, start, duration, load_kwh, store=None,
                     with_trace=False, ambient_by_scenario=None,
                     scenario_probs=None):
    """用已聚合的屋顶出力求单张班表,可复用给成千上百次拖动试算。"""
    per_scenario = simulate_store(start, duration, load_kwh, pv_by_scenario,
                                  store, ambient_by_scenario)
    summary = summarize(per_scenario, (store or STORE)["T_LIMIT"],
                        scenario_probs)
    summary["start"] = start
    summary["duration"] = duration
    summary["load_kwh"] = load_kwh
    if with_trace:
        summary["hourly"] = _hourly_trace(start, duration, load_kwh,
                                          pv_by_scenario, per_scenario,
                                          scenario_probs)
    return summary


def _hourly_trace(start, duration, load_kwh, pv_by_scenario, per_scenario,
                  scenario_probs=None):
    probs = scenario_probs or {sc: spec["prob"]
                               for sc, spec in SCENARIOS.items()}
    total_prob = sum(probs.get(sc, 0.0) for sc in per_scenario)
    power = load_kwh / duration
    hourly = []
    for hour in range(HOURS):
        cool_kw = power if _window_active(start, duration, hour) else 0.0
        expected_pv = 0.0
        expected_buy = 0.0
        for sc in per_scenario:
            p = probs.get(sc, 0.0)
            expected_pv += p * pv_by_scenario[sc][hour]
            expected_buy += p * max(0.0, cool_kw - pv_by_scenario[sc][hour])
        if total_prob:
            expected_pv /= total_prob
            expected_buy /= total_prob
        hourly.append({
            "hour": hour,
            "active": bool(cool_kw),
            "cool_kw": cool_kw,
            "expected_pv_kw": expected_pv,
            "expected_purchase_kwh": expected_buy,
            "temps": {sc: per_scenario[sc]["temps"][hour]
                      for sc in per_scenario},
        })
    return hourly


def evaluate_schedule(predictions, station_ids, start, duration, load_kwh,
                      store=None, with_trace=False):
    """单张班表求值:同一份批量预测,聚合后仿真,不做逐站重复推理。"""
    pv = aggregate_pv(predictions, station_ids)
    return evaluate_with_pv(pv, start, duration, load_kwh, store, with_trace)


def evaluate_individual_schedule(bundle, requests, station_ids, start,
                                 duration, load_kwh, store=None):
    """参考路径:逐电站、逐情景单独推理后再合成同一张班表。"""
    predictions = predict_individual(bundle, requests)
    return evaluate_schedule(predictions, station_ids, start, duration,
                             load_kwh, store)


def recommend(predictions, station_ids, duration, load_kwh, store=None,
              candidate_starts=None, with_trace=True):
    """枚举候选时段,按预计购电最小且库温达标选推荐,并用同组预测核验。"""
    store = dict(STORE if store is None else store)
    pv = aggregate_pv(predictions, station_ids)
    starts = list(range(HOURS)) if candidate_starts is None \
        else list(candidate_starts)
    trials = [evaluate_with_pv(pv, start, duration, load_kwh, store)
              for start in starts]
    feasible = [t for t in trials if t["feasible"]]
    pool = feasible if feasible else trials
    best = min(pool, key=lambda t: (t["expected_purchase_kwh"],
                                    t["worst_max_temp_c"], t["start"]))
    verification = evaluate_with_pv(pv, best["start"], best["duration"],
                                    best["load_kwh"], store,
                                    with_trace=with_trace)
    return {
        "recommended": verification,
        "verified_from_batch": True,
        "verification_matches": (
            abs(verification["expected_purchase_kwh"]
                - best["expected_purchase_kwh"]) <= 1e-9
            and abs(verification["worst_max_temp_c"]
                    - best["worst_max_temp_c"]) <= 1e-9),
        "any_feasible": bool(feasible),
        "trials": trials,
    }


def station_contexts(trainer, cloud_enabled, step):
    """当前步各生效电站的云量有效性与待核标记。

    待核只表示"天气数据本身缺报/不可用";整条云量通道被主动切掉属于配置行为,
    不算缺报,因此不挂待核标记。
    """
    contexts = []
    for sid in trainer.meta["stations"]:
        if not trainer.timeline.station_active(sid, step):
            continue
        field_ok = trainer.timeline.field_valid(sid, "cloud", step)
        valid = cloud_enabled and field_ok
        if not cloud_enabled:
            pending = False
            reason = "云量通道已切"
        elif not field_ok:
            pending = True
            reason = trainer.timeline.field_status(sid, "cloud", step)[1]
        else:
            pending = False
            reason = "云量有效"
        contexts.append({
            "id": sid,
            "cloud_valid": valid,
            "pending_review": pending,
            "cloud_reason": reason,
        })
    return contexts


def pending_hours(stations):
    """日照时段内只要有电站天气缺报,就给该小时挂待核标记。

    待核只看 pending_review(真实缺报/不可用),主动切掉云量通道不算缺报。
    夜间光伏为 0、不依赖云量,缺报不影响班表,因此不标待核。
    """
    flagged = set()
    for st in stations:
        if not st.get("pending_review", False):
            continue
        for hour in range(HOURS):
            if solar_shape(hour) > 0.0:
                flagged.add(hour)
    return sorted(flagged)


def pending_detail(stations):
    """按电站列出待核原因,供界面标注具体是哪座屋顶。"""
    return [{"id": st["id"], "reason": st.get("cloud_reason", "天气缺报")}
            for st in stations if st.get("pending_review", False)]
