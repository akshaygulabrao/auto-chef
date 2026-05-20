#!/usr/bin/env python
"""Wrap lerobot-record with per-stage timing to find the real bottleneck.

Patches SOFollower.get_observation, SOFollower.send_action, and
LeRobotDataset.add_frame to record per-call durations, then runs the
normal deploy. Prints stats on exit.
"""
import atexit
import statistics
import sys
import time
from collections import defaultdict

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils import control_utils
from lerobot.datasets import feature_utils
from lerobot.policies import utils as policy_utils

samples: dict[str, list[float]] = defaultdict(list)


def make_timer(name, original):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            samples[name].append((time.perf_counter() - t0) * 1000)
    return wrapper


SOFollower.get_observation = make_timer("get_observation", SOFollower.get_observation)
SOFollower.send_action = make_timer("send_action", SOFollower.send_action)
LeRobotDataset.add_frame = make_timer("add_frame", LeRobotDataset.add_frame)
ACTPolicy.select_action = make_timer("select_action", ACTPolicy.select_action)
control_utils.predict_action = make_timer("predict_action", control_utils.predict_action)
feature_utils.build_dataset_frame = make_timer("build_dataset_frame", feature_utils.build_dataset_frame)
policy_utils.make_robot_action = make_timer("make_robot_action", policy_utils.make_robot_action)

# lerobot_record imported these by name; patch the bindings in that module too.
import lerobot.scripts.lerobot_record as _rec
_rec.predict_action = control_utils.predict_action
_rec.build_dataset_frame = feature_utils.build_dataset_frame
_rec.make_robot_action = policy_utils.make_robot_action

# Patch the processor pipeline __call__ — RobotProcessorPipeline is an alias of DataProcessorPipeline.
from lerobot.processor.pipeline import DataProcessorPipeline
_orig_pipeline_call = DataProcessorPipeline.__call__
DataProcessorPipeline.__call__ = make_timer("processor_pipeline_call", _orig_pipeline_call)


@atexit.register
def report():
    print("\n=== per-stage timing (ms) ===", file=sys.stderr)
    for name, vals in samples.items():
        if not vals:
            continue
        s = sorted(vals)
        n = len(s)
        mean = statistics.mean(vals)
        print(
            f"{name:20s} n={n:5d} mean={mean:6.2f} p50={s[n // 2]:6.2f} "
            f"p95={s[int(n * 0.95)]:6.2f} max={max(s):6.2f}",
            file=sys.stderr,
        )


# Hand off to lerobot-record's main with the rest of argv
from lerobot.scripts.lerobot_record import main as record_main

# argv was passed in from caller
record_main()
