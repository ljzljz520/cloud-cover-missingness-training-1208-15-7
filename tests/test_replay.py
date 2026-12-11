import unittest

from workbench.replay import replay_case, replay_recovery_sequence
from workbench.samples import load_dataset

TOLERANCE = 0.0007


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_true_zero_cloud_case(self):
        result = replay_case(self.dataset, "true_zero_cloud")
        for row in result["timeline"]:
            self.assertEqual(row["arrived"], row["accepted"])
        self.assertLessEqual(result["publication"]["max_diff"], TOLERANCE)
        self.assertIn("ST-01", result["publication"]["batch_stations"])

    def test_missing_cloud_case(self):
        result = replay_case(self.dataset, "missing_cloud")
        accepted = [row["accepted"] for row in result["timeline"]]
        self.assertEqual(accepted, [0, 0, 0])
        self.assertLessEqual(result["publication"]["max_diff"], TOLERANCE)
        self.assertNotIn("ST-02", result["publication"]["batch_stations"])

    def test_station_withdrawal_case(self):
        result = replay_case(self.dataset, "station_withdrawal")
        row = result["timeline"][0]
        self.assertEqual(row["arrived"], 1)
        self.assertEqual(row["accepted"], 0)
        self.assertLessEqual(result["publication"]["max_diff"], TOLERANCE)
        self.assertNotIn("ST-03", result["publication"]["batch_stations"])

    def test_recovery_sequence_two_publications(self):
        result = replay_recovery_sequence(self.dataset)
        pubs = result["publications"]
        self.assertEqual(len(pubs), 3)
        for pub in pubs:
            self.assertLessEqual(pub["max_diff"], TOLERANCE, pub["tag"])

        guard = result["zero_leak_guard"]
        self.assertFalse(guard["stoppage_batch_has_station"],
                         "停报批次不得包含 ST-02")
        self.assertTrue(guard["stoppage_republish_identical"],
                        "停报参考两次发布必须一致,不得事后改成云量零")

        stoppage, _, recovery = pubs
        self.assertNotIn("ST-02", stoppage["batch_stations"])
        self.assertIn("ST-02", recovery["batch_stations"])
        self.assertEqual(recovery["step"], result["effective_step"])

    def test_holdout_changes_from_effective_step(self):
        result = replay_recovery_sequence(self.dataset)
        effective = result["effective_step"]
        traj = {t["step"]: t for t in result["holdout_trajectory"]}
        self.assertFalse(traj[effective - 1]["st02_uses_full_model"])
        self.assertTrue(traj[effective]["st02_uses_full_model"])
        before = traj[effective - 1]["st02_holdout_rmse"]
        after = traj[effective]["st02_holdout_rmse"]
        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertNotAlmostEqual(before, after, places=6,
                                  msg="留出校验应从约定生效步开始改动")


if __name__ == "__main__":
    unittest.main()
