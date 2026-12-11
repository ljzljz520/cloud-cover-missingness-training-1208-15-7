import http.client
import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

from workbench.server import Workbench, make_handler


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workbench = Workbench()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                         make_handler(cls.workbench))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        return resp.status, body

    def _post(self, path, payload):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", path, json.dumps(payload),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        return resp.status, json.loads(body)

    def test_ui_served(self):
        status, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("发电预测工作桌".encode("utf-8"), body)

    def test_state_exposes_field_validity_and_scores(self):
        status, body = self._get("/api/state")
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertIn("stations", state)
        st02 = next(s for s in state["stations"] if s["id"] == "ST-02")
        self.assertIn("cloud", st02["fields"])
        self.assertIn("valid", st02["fields"]["cloud"])
        self.assertIsNotNone(state["train"]["rmse"])
        self.assertIn("holdout_rmse", st02)

    def test_channel_toggle_retrains_and_updates_scores(self):
        status, _ = self._post("/api/channel", {"cloud": False})
        self.assertEqual(status, 200)
        deadline = time.time() + 30
        state = {}
        while time.time() < deadline:
            _, body = self._get("/api/state")
            state = json.loads(body)
            if not state["retraining"] and not state["cloud_enabled"]:
                break
            time.sleep(0.1)
        self.assertFalse(state["cloud_enabled"])
        self.assertFalse(state["retraining"])
        self.assertEqual(state["round"], 40)
        for st in state["stations"]:
            self.assertEqual(st["fields"]["cloud"]["status"], "disabled")
            self.assertEqual(st["model"], "no-cloud")
        self._post("/api/channel", {"cloud": True})

    def test_replay_endpoint(self):
        status, body = self._post("/api/replay",
                                  {"scenario": "recovery_sequence"})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["publications"]), 3)
        for pub in body["publications"]:
            self.assertLessEqual(pub["max_diff"], 0.0007)

    def test_unknown_scenario_rejected(self):
        status, _ = self._post("/api/replay", {"scenario": "nope"})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
