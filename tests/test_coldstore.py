"""冷库次日预冷排班试算:等价性、缺报待核、推荐核验、历史回放与性能。"""

import time
import unittest

from workbench import benchmark, coldstore, history
from workbench.inference import ModelBundle, max_key_diff, predict_individual
from workbench.samples import load_dataset
from workbench.train import Trainer

PURCHASE_TOL = 0.02          # 分区挪动/逐站单独的电池偏差上限(kWh)
REPLAY_PURCHASE_TOL = 0.3    # 回放购电偏差上限(kWh)
REPLAY_TEMP_TOL = 0.4        # 回放最高库温差上限(°C)
PERF_LIMIT_S = 2.0           # 300 张班表 / 4 核


def _trained_bundle():
    trainer = Trainer(load_dataset())
    for _ in range(40):
        trainer.train_round()
    return ModelBundle.from_trainer(trainer)


class ScheduleEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = _trained_bundle()
        cls.station_ids = ["ST-01", "ST-02", "ST-03", "ST-04"]
        # ST-02 云量缺报 -> 该屋顶回退无云量模型。
        cls.stations = [
            {"id": "ST-01", "cloud_valid": True},
            {"id": "ST-02", "cloud_valid": False},
            {"id": "ST-03", "cloud_valid": True},
            {"id": "ST-04", "cloud_valid": True},
        ]
        cls.predictions, cls.requests = coldstore.predict_batch(
            cls.bundle, cls.stations, n_shards=4)

    def test_batch_matches_individual_predictions(self):
        individual = predict_individual(self.bundle, self.requests)
        self.assertEqual(set(self.predictions), set(individual))
        self.assertLessEqual(max_key_diff(self.predictions, individual), 1e-12)

    def test_moving_missing_cloud_station_between_partitions(self):
        """把云量缺报的电站挪到别的分区,预测与班表购电都不变。"""
        from workbench.inference import predict_sharded
        baseline = coldstore.evaluate_schedule(
            self.predictions, self.station_ids, start=9, duration=6,
            load_kwh=180.0)
        for moved in ({"ST-01": 0, "ST-02": 3, "ST-03": 0, "ST-04": 3},
                      {"ST-01": 3, "ST-02": 0, "ST-03": 0, "ST-04": 0},
                      {"ST-01": 0, "ST-02": 1, "ST-03": 2, "ST-04": 3}):
            preds = predict_sharded(self.bundle, self.requests, n_shards=4,
                                    assignment=moved)
            result = coldstore.evaluate_schedule(
                preds, self.station_ids, start=9, duration=6, load_kwh=180.0)
            self.assertLessEqual(
                abs(result["expected_purchase_kwh"]
                    - baseline["expected_purchase_kwh"]), PURCHASE_TOL)

    def test_first_compare_every_start(self):
        """每张班表:批量 vs 逐站单独推算,购电差都 <= 0.02 kWh。"""
        individual = predict_individual(self.bundle, self.requests)
        for start in range(24):
            batch_summary = coldstore.evaluate_schedule(
                self.predictions, self.station_ids, start, 6, 190.0)
            indiv_summary = coldstore.evaluate_schedule(
                individual, self.station_ids, start, 6, 190.0)
            self.assertLessEqual(
                abs(batch_summary["expected_purchase_kwh"]
                    - indiv_summary["expected_purchase_kwh"]), PURCHASE_TOL)

    def test_recommendation_verified_by_same_batch(self):
        rec = coldstore.recommend(self.predictions, self.station_ids,
                                  duration=6, load_kwh=180.0)
        self.assertTrue(rec["verified_from_batch"])
        self.assertTrue(rec["verification_matches"])
        self.assertTrue(rec["recommended"]["feasible"])
        # 推荐时段须来自同组预测的最小购电可行解。
        best = min(rec["recommended"]["expected_purchase_kwh"]
                   for t in rec["trials"] if t["feasible"])
        self.assertAlmostEqual(rec["recommended"]["expected_purchase_kwh"],
                               best, places=9)


class PendingReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from workbench.validity import Timeline
        cls.dataset = load_dataset()
        cls.timeline = Timeline(cls.dataset["events"])

    def _stations(self, step):
        out = []
        for sid in self.dataset["meta"]["stations"]:
            if not self.timeline.station_active(sid, step):
                continue
            valid = self.timeline.field_valid(sid, "cloud", step)
            out.append({"id": sid, "cloud_valid": valid,
                        "pending_review": not valid,
                        "cloud_reason": self.timeline.field_status(
                            sid, "cloud", step)[1] or "云量有效"})
        return out

    def test_missing_cloud_flags_pending_on_daylight_hours(self):
        stations = self._stations(4)  # ST-02 缺报
        flagged = coldstore.pending_hours(stations)
        self.assertTrue(flagged)
        self.assertNotIn(0, flagged)          # 夜间不依赖云量,不标
        self.assertNotIn(23, flagged)
        self.assertIn(12, flagged)
        detail = coldstore.pending_detail(stations)
        self.assertIn("ST-02", {d["id"] for d in detail})

    def test_recovered_day_has_no_pending(self):
        stations = self._stations(7)  # ST-02 已恢复
        self.assertEqual(coldstore.pending_hours(stations), [])
        self.assertEqual(coldstore.pending_detail(stations), [])


class HistoryReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = history.load_dataset()
        cls.bundle = _trained_bundle()
        cls.result = benchmark.replay_all(cls.dataset, cls.bundle)

    def test_same_model_version_as_record_generation(self):
        """回放所用模型必须与历史记录生成时同一版本。"""
        self.assertEqual(self.dataset["meta"]["model_version"],
                         self.bundle.version)

    def test_twenty_days_present(self):
        self.assertEqual(len(self.result["rows"]), 20)

    def test_purchase_within_tolerance_of_meter(self):
        summary = self.result["summary"]
        self.assertLess(summary["max_batch_vs_meter_purchase_kwh"],
                        REPLAY_PURCHASE_TOL)

    def test_max_temp_within_tolerance_of_thermometer(self):
        summary = self.result["summary"]
        self.assertLess(summary["max_temp_vs_meter_c"], REPLAY_TEMP_TOL)

    def test_batch_matches_individual_replay(self):
        summary = self.result["summary"]
        self.assertLessEqual(summary["max_batch_vs_individual_purchase_kwh"],
                             PURCHASE_TOL)
        self.assertLessEqual(summary["max_temp_vs_individual_c"], REPLAY_TEMP_TOL)

    def test_moved_partition_consistent(self):
        self.assertLessEqual(
            self.result["summary"]["max_moved_partition_vs_batch_kwh"],
            PURCHASE_TOL)


class BatchPerformanceTest(unittest.TestCase):
    def test_300_schedules_under_2s_on_4_cores(self):
        bundle = _trained_bundle()
        dataset = history.load_dataset()
        seconds = benchmark.batch_replay_timing(300, n_workers=4,
                                                bundle=bundle,
                                                dataset=dataset)
        self.assertLess(seconds, PERF_LIMIT_S,
                        "300 张班表耗时 %.3f 秒超限" % seconds)


if __name__ == "__main__":
    unittest.main()
