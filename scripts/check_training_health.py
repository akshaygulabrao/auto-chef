"""Read a lerobot train.log and emit a dataloader-vs-compute health verdict.

Designed to run on the vast.ai remote (rsync'd over by train_cloud.sh step 2).
Blocks until at least --min-lines `step:` lines are present, then averages
their `updt_s` and `data_s` fields and emits a ratio + verdict.

Exit codes:
  0  HEALTHY or BORDERLINE (ratio < --max-ratio)
  1  DATALOADER_BOUND (ratio >= --max-ratio) — caller can use this as a
     cancellation signal
  2  Timeout: not enough step lines appeared within --timeout-s
"""

import argparse
import re
import statistics
import sys
import time

PATTERN = re.compile(r"step:\S+.*?updt_s:([0-9.]+).*?data_s:([0-9.]+)")


def parse_log(path: str):
    try:
        with open(path) as f:
            content = f.read().replace("\r", "\n")
    except FileNotFoundError:
        return []
    return PATTERN.findall(content)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log_path")
    ap.add_argument("--min-lines", type=int, default=5)
    ap.add_argument("--max-ratio", type=float, default=2.0)
    ap.add_argument("--timeout-s", type=int, default=300)
    args = ap.parse_args()

    deadline = time.time() + args.timeout_s
    rows: list = []
    while time.time() < deadline:
        rows = parse_log(args.log_path)
        if len(rows) >= args.min_lines:
            break
        time.sleep(10)
    if len(rows) < args.min_lines:
        print(
            f"timeout: only {len(rows)} step lines after {args.timeout_s}s",
            file=sys.stderr,
        )
        return 2

    recent = rows[-args.min_lines:]
    updt = statistics.mean(float(r[0]) for r in recent)
    data = statistics.mean(float(r[1]) for r in recent)
    ratio = data / updt if updt > 0 else float("inf")

    if ratio < 1.0:
        verdict = "HEALTHY"
    elif ratio < args.max_ratio:
        verdict = "BORDERLINE"
    else:
        verdict = "DATALOADER_BOUND"

    print(
        f"data_s={data:.3f} updt_s={updt:.3f} ratio={ratio:.2f} ({verdict}) "
        f"over last {len(recent)} steps"
    )
    return 1 if verdict == "DATALOADER_BOUND" else 0


if __name__ == "__main__":
    sys.exit(main())
