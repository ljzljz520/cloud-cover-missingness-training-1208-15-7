import unittest

from workbench import model
from workbench.federated import (centralized_one_step, federated_one_step,
                                 make_eval_grid, max_prediction_diff)
from workbench.samples import load_dataset
from workbench.train import Trainer

TOLERANCE = 0.0007
LR = 0.4


class FederatedAccuracyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.trainer = Trainer(cls.dataset)
        cls.features = model.enabled_features(cloud_enabled=True)
        cls.eval_grid = make_eval_grid()

    def _check_step(self, step):
        batch = self.trainer.valid_batch(step, cloud_enabled=True)
        self.assertTrue(batch, "有效批次不应为空")
        w, b = model.init_params(self.features)
        fw, fb = federated_one_step(batch, w, b, LR, self.features)
        cw, cb = centralized_one_step(batch, w, b, LR, self.features)
        diff = max_prediction_diff(fw, fb, cw, cb, self.eval_grid,
                                   self.features)
        self.assertLessEqual(
            diff, TOLERANCE,
            "第 %d 步:双进程单步与集中式有效样本结果最大差 %.3e 超限" %
            (step, diff))
        return diff

    def test_normal_step_matches(self):
        self._check_step(0)

    def test_stoppage_step_matches(self):
        self._check_step(5)

    def test_recovery_effective_step_matches(self):
        self._check_step(7)

    def test_all_train_steps_match(self):
        worst = max(self._check_step(s)
                    for s in self.dataset["meta"]["train_steps"])
        self.assertLessEqual(worst, TOLERANCE)


if __name__ == "__main__":
    unittest.main()
