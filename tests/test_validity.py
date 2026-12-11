import unittest

from workbench import model
from workbench.samples import load_dataset
from workbench.train import Trainer
from workbench.validity import Timeline


class ValidityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.timeline = Timeline(cls.dataset["events"])
        cls.trainer = Trainer(cls.dataset)

    def _obs(self, station, step):
        return [o for o in self.dataset["observations"]
                if o["station"] == station and o["step"] == step]

    def test_true_zero_cloud_is_valid_and_kept(self):
        obs = self._obs("ST-01", 2)
        self.assertTrue(obs)
        for o in obs:
            self.assertEqual(o["features"]["cloud"], 0.0)
            self.assertTrue(self.timeline.sample_valid(
                o, 2, model.FEATURES, True))
        batch = self.trainer.valid_batch(2, cloud_enabled=True)
        st01 = [o for o in batch if o["station"] == "ST-01"]
        self.assertEqual(len(st01), len(obs))
        self.assertTrue(all(o["features"]["cloud"] == 0.0 for o in st01))

    def test_missing_cloud_excluded_not_zeroed(self):
        obs = self._obs("ST-02", 4)
        self.assertTrue(obs)
        self.assertTrue(all(o["features"]["cloud"] is None for o in obs))
        batch = self.trainer.valid_batch(4, cloud_enabled=True)
        self.assertNotIn("ST-02", {o["station"] for o in batch})

    def test_stale_cache_excluded_not_zeroed(self):
        obs = self._obs("ST-02", 5)
        self.assertTrue(obs)
        self.assertTrue(all(o["field_status"].get("cloud") == "stale"
                            for o in obs))
        batch = self.trainer.valid_batch(5, cloud_enabled=True)
        self.assertNotIn("ST-02", {o["station"] for o in batch})
        for o in obs:
            self.assertFalse(self.timeline.sample_valid(
                o, 5, model.FEATURES, True))

    def test_pending_before_effective_step_excluded(self):
        obs = self._obs("ST-02", 6)
        self.assertTrue(obs)
        status, _ = self.timeline.field_status("ST-02", "cloud", 6)
        self.assertEqual(status, "pending")
        batch = self.trainer.valid_batch(6, cloud_enabled=True)
        self.assertNotIn("ST-02", {o["station"] for o in batch})

    def test_recovery_from_effective_step(self):
        effective = self.dataset["meta"]["cloud_recovery_effective_step"]
        self.assertEqual(effective, 7)
        status, _ = self.timeline.field_status("ST-02", "cloud", effective)
        self.assertEqual(status, "ok")
        batch = self.trainer.valid_batch(effective, cloud_enabled=True)
        st02 = [o for o in batch if o["station"] == "ST-02"]
        self.assertTrue(st02)
        self.assertTrue(all(o["features"]["cloud"] == 0.0 for o in st02))

    def test_station_withdrawal_excludes_late_arrival(self):
        obs = self._obs("ST-03", 5)
        self.assertEqual(len(obs), 1)
        self.assertFalse(self.timeline.station_active("ST-03", 5))
        self.assertFalse(self.timeline.sample_valid(
            obs[0], 5, model.FEATURES, True))
        batch = self.trainer.valid_batch(5, cloud_enabled=True)
        self.assertNotIn("ST-03", {o["station"] for o in batch})

    def test_stoppage_update_differs_from_zero_imputation(self):
        """停报若被当成云量零更新,结果必须不同,证明管线没有这么做。"""
        batch = self.trainer.valid_batch(5, cloud_enabled=True)
        features = model.enabled_features(True)
        w0, b0 = model.init_params(features)
        w_ok, b_ok = model.gradient_step(batch, w0, b0, 0.4, features)

        poisoned = list(batch)
        for o in self._obs("ST-02", 5):
            clone = dict(o)
            clone["features"] = dict(o["features"], cloud=0.0)
            poisoned.append(clone)
        w_bad, b_bad = model.gradient_step(poisoned, w0, b0, 0.4, features)
        self.assertNotEqual(w_ok, w_bad)

    def test_cloud_channel_toggle_makes_station_valid(self):
        obs = self._obs("ST-02", 5)
        self.assertTrue(all(self.timeline.sample_valid(
            o, 5, model.FEATURES, False) for o in obs))
        batch = self.trainer.valid_batch(5, cloud_enabled=False)
        self.assertIn("ST-02", {o["station"] for o in batch})

    def test_station_fields_display(self):
        fields = self.timeline.station_fields("ST-02", 5, model.FEATURES, True)
        self.assertFalse(fields["cloud"]["valid"])
        self.assertEqual(fields["cloud"]["status"], "stale")
        self.assertTrue(fields["ghi"]["valid"])
        fields = self.timeline.station_fields("ST-01", 2, model.FEATURES, False)
        self.assertEqual(fields["cloud"]["status"], "disabled")


if __name__ == "__main__":
    unittest.main()
