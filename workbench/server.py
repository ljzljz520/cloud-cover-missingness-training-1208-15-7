"""工作桌 HTTP 服务:界面 + 实时状态 API + 通道切换 + 场景回放。"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import model, replay, samples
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
