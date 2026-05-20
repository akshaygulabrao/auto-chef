#!/usr/bin/env python
"""Measure Feetech bus read/write latency on the SO follower.

Sends goal == current position so the arm does not move.
"""
import statistics
import time

from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig

WARMUP = 10
N = 200

cfg = SO101FollowerConfig(
    port="/dev/cu.usbmodem58FA0963261",
    id="auto_chef_follower",
    cameras={},
)
robot = SOFollower(cfg)
robot.connect()

# Use current position as goal so the arm holds still.
present = robot.bus.sync_read("Present_Position")
hold_goal = dict(present)

for _ in range(WARMUP):
    robot.bus.sync_read("Present_Position")
    robot.bus.sync_write("Goal_Position", hold_goal)

read_ms = []
for _ in range(N):
    t0 = time.perf_counter()
    robot.bus.sync_read("Present_Position")
    read_ms.append((time.perf_counter() - t0) * 1000)

write_ms = []
for _ in range(N):
    t0 = time.perf_counter()
    robot.bus.sync_write("Goal_Position", hold_goal)
    write_ms.append((time.perf_counter() - t0) * 1000)

rw_ms = []
for _ in range(N):
    t0 = time.perf_counter()
    robot.bus.sync_read("Present_Position")
    robot.bus.sync_write("Goal_Position", hold_goal)
    rw_ms.append((time.perf_counter() - t0) * 1000)

robot.disconnect()


def report(label, samples):
    s = sorted(samples)
    n = len(s)
    mean = statistics.mean(samples)
    print(f"{label}: n={n}")
    print(f"  mean: {mean:6.2f} ms  ({1000/mean:6.1f} Hz)")
    print(f"  p50:  {s[n // 2]:6.2f} ms")
    print(f"  p95:  {s[int(n * 0.95)]:6.2f} ms")
    print(f"  max:  {max(s):6.2f} ms")


report("sync_read  Present_Position", read_ms)
report("sync_write Goal_Position   ", write_ms)
report("read + write (deploy step) ", rw_ms)
