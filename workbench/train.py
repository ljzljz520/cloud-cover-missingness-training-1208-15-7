"""训练器:双模型(全特征 / 无云量)轮训,留出校验,内存稳定的 120 轮入口。"""

import argparse
import gc
import resource
import sys

from . import model
from .federated import TwoProcessStepper
from .samples import load_dataset
from .validity import Timeline


class Trainer:
    """每个训练步取对应全局有效批次,分别更新全特征模型与无云量模型。"""

    def __init__(self, dataset, lr=0.4):
        self.dataset = dataset
        self.meta = dataset["meta"]
        self.timeline = Timeline(dataset["events"])
        self.lr = lr
        self.train_steps = self.meta["train_steps"]
        self.holdout_steps = self.meta["holdout_steps"]
        self._by_step = {}
        for obs in dataset["observations"]:
            self._by_step.setdefault(obs["step"], []).append(obs)
        self.reset()

    def reset(self):
        self.full_features = model.enabled_features(cloud_enabled=True)
        self.free_features = model.enabled_features(cloud_enabled=False)
        self.full_w, self.full_b = model.init_params(self.full_features)
        self.free_w, self.free_b = model.init_params(self.free_features)
        self.round = 0
        self.scores = {"train_rmse": None, "train_r2": None, "holdout": {}}

    def valid_batch(self, step, cloud_enabled):
        obs = self._by_step.get(step, [])
        return [o for o in obs if self.timeline.sample_valid(
            o, step, model.FEATURES, cloud_enabled)]

    def station_model(self, station, step, cloud_enabled):
        """电站当前应使用的模型:云量通道被切或该站云量无效时回退到无云量模型。"""
        if not cloud_enabled:
            return self.free_w, self.free_b, self.free_features
        if not self.timeline.field_valid(station, "cloud", step):
            return self.free_w, self.free_b, self.free_features
        return self.full_w, self.full_b, self.full_features

    def train_round(self, stepper=None, cloud_enabled=True):
        step = self.train_steps[self.round % len(self.train_steps)]
        if cloud_enabled:
            batch = self.valid_batch(step, cloud_enabled=True)
            if stepper is not None:
                self.full_w, self.full_b = stepper.step(
                    batch, self.full_w, self.full_b, self.lr, self.full_features)
            else:
                self.full_w, self.full_b = model.gradient_step(
                    batch, self.full_w, self.full_b, self.lr, self.full_features)
        free_batch = self.valid_batch(step, cloud_enabled=False)
        self.free_w, self.free_b = model.gradient_step(
            free_batch, self.free_w, self.free_b, self.lr, self.free_features)
        self.round += 1
        self._refresh_scores(step, cloud_enabled)
        return step

    def _refresh_scores(self, step, cloud_enabled):
        train_obs = []
        for s in self.train_steps:
            train_obs.extend(self.valid_batch(s, cloud_enabled))
        w, b, feats = (self.full_w, self.full_b, self.full_features) \
            if cloud_enabled else (self.free_w, self.free_b, self.free_features)
        self.scores["train_rmse"] = model.rmse(train_obs, w, b, feats)
        self.scores["train_r2"] = model.r_squared(train_obs, w, b, feats)
        holdout = {}
        for station in self.meta["stations"]:
            obs = [o for s in self.holdout_steps
                   for o in self._by_step.get(s, [])
                   if o["station"] == station
                   and self.timeline.sample_valid(
                       o, s, model.FEATURES, cloud_enabled)]
            sw, sb, sfeats = self.station_model(station, step, cloud_enabled)
            holdout[station] = model.rmse(obs, sw, sb, sfeats)
        self.scores["holdout"] = holdout

    def run(self, rounds, cloud_enabled=True, use_processes=False,
            on_round=None):
        stepper = TwoProcessStepper() if use_processes else None
        try:
            for _ in range(rounds):
                step = self.train_round(stepper=stepper,
                                        cloud_enabled=cloud_enabled)
                if on_round is not None:
                    on_round(self.round, step, self.scores)
        finally:
            if stepper is not None:
                stepper.close()
        return self.scores


def peak_rss_kib():
    self_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return self_kib, child_kib


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--processes", action="store_true")
    parser.add_argument("--dual-core", action="store_true")
    parser.add_argument("--report-rss", action="store_true")
    args = parser.parse_args(argv)

    if args.dual_core:
        try:
            import os
            os.sched_setaffinity(0, {0, 1})
        except (AttributeError, OSError):
            pass

    dataset = load_dataset()
    trainer = Trainer(dataset)
    gc.collect()
    trainer.run(args.rounds, use_processes=args.processes)
    gc.collect()

    self_kib, child_kib = peak_rss_kib()
    if args.report_rss:
        print("PEAK_RSS_SELF_KIB=%d" % self_kib)
        print("PEAK_RSS_CHILD_KIB=%d" % child_kib)
    print("ROUNDS=%d" % trainer.round)
    print("TRAIN_RMSE=%.6f" % trainer.scores["train_rmse"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
