#!/usr/bin/env python
"""Measure raw camera capture latency at 640x480 @ 30fps."""
import statistics
import time
import cv2

WARMUP = 15
N = 200

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

for _ in range(WARMUP):
    cap.read()

times_ms = []
for _ in range(N):
    t0 = time.perf_counter()
    ok, _ = cap.read()
    if not ok:
        raise RuntimeError("camera read failed")
    times_ms.append((time.perf_counter() - t0) * 1000)

cap.release()

times_ms.sort()
mean = statistics.mean(times_ms)
print(f"camera read() over {N} frames at 640x480, target 30fps:")
print(f"  mean: {mean:6.2f} ms  ({1000/mean:5.1f} Hz)")
print(f"  p50:  {times_ms[N // 2]:6.2f} ms")
print(f"  p95:  {times_ms[int(N * 0.95)]:6.2f} ms")
print(f"  max:  {max(times_ms):6.2f} ms")
