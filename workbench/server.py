"""工作桌 HTTP 服务:界面 + 实时状态 API + 通道切换 + 场景回放。"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import coldstore, history, model, replay, samples
from .inference import ModelBundle
from .train import Trainer

UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html")
RETRAIN_ROUNDS = 40


class Workbench:
    def __init__(self):
        samples.ensure_dataset()
        self.dataset = samples.load_dataset()
        self.trainer = Trainer(self.dataset)
        self.cloud_enabled = True
        self.step = 0
        self.retraining = False
        self.lock = threading.Lock()
        self.trainer.run(RETRAIN_ROUNDS, cloud_enabled=True)
        self._schedule_key = None
        self._schedule_cache = None

    def _bundle(self):
        return ModelBundle.from_trainer(self.trainer)

    def schedule_context(self, step_override=None):
        """当前步生效电站、云量有效性、缺报待核标记与同一版本模型。"""
        with self.lock:
            trainer = self.trainer
            enabled = self.cloud_enabled
            step = self.step if step_override is None else step_override
        bundle = self._bundle()
        stations = coldstore.station_contexts(trainer, enabled, step)
        return {
            "bundle": bundle,
            "stations": stations,
            "station_ids": [s["id"] for s in stations],
            "step": step,
            "cloud_enabled": enabled,
        }

    def _ensure_batch(self, context):
        """同一模型版本 + 同一组电站时复用批量预测,拖动时段只需重新仿真。"""
        key = (context["bundle"].version,
               tuple((s["id"], s["cloud_valid"]) for s in context["stations"]))
        if key != self._schedule_key:
            predictions, _ = coldstore.predict_batch(
                context["bundle"], context["stations"], n_shards=4)
            self._schedule_key = key
            self._schedule_cache = predictions
        return self._schedule_cache

    def schedule_plan(self, payload):
        step_override = payload.get("step")
        if step_override is not None:
            step_override = int(step_override)
        context = self.schedule_context(step_override)
        duration = int(payload.get("duration", coldstore.DEFAULT_DURATION))
        duration = max(1, min(24, duration))
        load = float(payload.get("load_kwh", coldstore.DEFAULT_LOAD_KWH))
        with self.lock:
            predictions = self._ensure_batch(context)
        rec = coldstore.recommend(predictions, context["station_ids"],
                                  duration, load)
        pending_hours = coldstore.pending_hours(context["stations"])
        return {
            "model_version": context["bundle"].version,
            "step": context["step"],
            "cloud_enabled": context["cloud_enabled"],
            "stations": context["stations"],
            "pending_hours": pending_hours,
            "pending_detail": coldstore.pending_detail(context["stations"]),
            "duration": duration,
            "load_kwh": load,
            "recommended": rec["recommended"],
            "verification_matches": rec["verification_matches"],
            "any_feasible": rec["any_feasible"],
            "trials": [{"start": t["start"],
                        "expected_purchase_kwh": t["expected_purchase_kwh"],
                        "worst_max_temp_c": t["worst_max_temp_c"],
                        "feasible": t["feasible"]} for t in rec["trials"]],
        }

    def schedule_trial(self, payload):
        """拖动某一时段试算:复用批量预测,只跑热学仿真。"""
        step_override = payload.get("step")
        if step_override is not None:
            step_override = int(step_override)
        context = self.schedule_context(step_override)
        start = int(payload.get("start", 0)) % 24
        duration = int(payload.get("duration", coldstore.DEFAULT_DURATION))
        duration = max(1, min(24, duration))
        load = float(payload.get("load_kwh", coldstore.DEFAULT_LOAD_KWH))
        with self.lock:
            predictions = self._ensure_batch(context)
        result = coldstore.evaluate_schedule(
            predictions, context["station_ids"], start, duration, load,
            with_trace=True)
        return {
            "model_version": context["bundle"].version,
            "stations": context["stations"],
            "pending_hours": coldstore.pending_hours(context["stations"]),
            "pending_detail": coldstore.pending_detail(context["stations"]),
            "trial": result,
        }

    def replay_history(self):
        dataset = history.load_dataset()
        from . import benchmark
        result = benchmark.replay_all(dataset, self._bundle())
        return result

    def benchmark_batch(self, payload):
        n_schedules = int(payload.get("n", 300))
        n_workers = int(payload.get("workers", 4))
        from . import benchmark
        seconds = benchmark.batch_replay_timing(n_schedules, n_workers,
                                                self._bundle(),
                                                history.load_dataset())
        return {"n_schedules": n_schedules, "workers": n_workers,
                "seconds": seconds}

    def set_channel(self, cloud_enabled):
        with self.lock:
            if self.cloud_enabled == cloud_enabled and not self.retraining:
                return
            self.cloud_enabled = cloud_enabled
            self.retraining = True
            self.trainer.reset()
        threading.Thread(target=self._retrain, daemon=True).start()

    def _retrain(self):
        def on_round(round_no, step, scores):
            with self.lock:
                self.step = step
        with self.lock:
            enabled = self.cloud_enabled
        self.trainer.run(RETRAIN_ROUNDS, cloud_enabled=enabled,
                         on_round=on_round)
        with self.lock:
            self.retraining = False

    def state(self):
        with self.lock:
            enabled = self.cloud_enabled
            step = self.step
            scores = dict(self.trainer.scores)
            retraining = self.retraining
            trainer = self.trainer
        stations = []
        for st in self.dataset["meta"]["stations"]:
            fields = trainer.timeline.station_fields(
                st, step, model.FEATURES, enabled)
            active = trainer.timeline.station_active(st, step)
            w, b, feats = trainer.station_model(st, step, enabled)
            obs = [o for o in self.dataset["observations"]
                   if o["station"] == st and o["step"] == step
                   and trainer.timeline.sample_valid(
                       o, step, model.FEATURES, enabled)]
            prediction = None
            if obs:
                preds = [model.predict(w, b, model.normalize(
                    o["features"], feats)) for o in obs]
                prediction = sum(preds) / len(preds)
            stations.append({
                "id": st,
                "active": active,
                "fields": fields,
                "model": "full" if feats == trainer.full_features else "no-cloud",
                "holdout_rmse": scores["holdout"].get(st),
                "prediction": prediction,
            })
        return {
            "cloud_enabled": enabled,
            "round": trainer.round,
            "step": step,
            "retraining": retraining,
            "train": {"rmse": scores["train_rmse"], "r2": scores["train_r2"]},
            "stations": stations,
        }

    def replay(self, scenario):
        if scenario == "recovery_sequence":
            return replay.replay_recovery_sequence(self.dataset)
        return replay.replay_case(self.dataset, scenario)


def make_handler(workbench):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_ui(self):
            with open(UI_PATH, "rb") as fh:
                body = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                self._send_ui()
            elif self.path == "/api/state":
                self._send_json(workbench.state())
            elif self.path == "/api/health":
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            try:
                payload = self._read_json()
            except (ValueError, KeyError):
                self._send_json({"error": "bad json"}, 400)
                return
            if self.path == "/api/channel":
                workbench.set_channel(bool(payload.get("cloud", True)))
                self._send_json({"ok": True,
                                 "cloud_enabled": workbench.cloud_enabled})
            elif self.path == "/api/replay":
                scenario = payload.get("scenario", "")
                known = set(samples.CASES) | {"recovery_sequence"}
                if scenario not in known:
                    self._send_json({"error": "unknown scenario"}, 400)
                    return
                self._send_json(workbench.replay(scenario))
            elif self.path == "/api/schedule/plan":
                self._send_json(workbench.schedule_plan(payload))
            elif self.path == "/api/schedule/trial":
                self._send_json(workbench.schedule_trial(payload))
            elif self.path == "/api/history/replay":
                self._send_json(workbench.replay_history())
            elif self.path == "/api/benchmark":
                self._send_json(workbench.benchmark_batch(payload))
            else:
                self._send_json({"error": "not found"}, 404)

        def log_message(self, *args):
            pass

    return Handler


def main():
    port = int(os.environ.get("PORT", "8722"))
    workbench = Workbench()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(workbench))
    print("workbench ready: http://127.0.0.1:%d" % port)
    server.serve_forever()


if __name__ == "__main__":
    main()
