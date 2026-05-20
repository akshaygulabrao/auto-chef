"""Re-encode lerobot dataset videos from AV1 to H.264 in place.

AV1 software decode is the dominant cost in lerobot's training data path. H.264
decodes ~5-10x faster on CPU and has hardware NVDEC support on the 4090.

Strategy: encode each .mp4 to a sibling .h264.tmp file first; only after every
encode succeeds do we move them over the originals atomically. info.json gets
updated last (with a .bak backup). Safe to abort midway — originals are only
replaced after every encode finished.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = Path("~/.cache/huggingface/lerobot/auto_chef/push_square_into_square").expanduser()
videos_dir = DATASET / "videos"
info_path = DATASET / "meta" / "info.json"


def main() -> int:
    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not on PATH", file=sys.stderr)
        return 2

    mp4s = sorted(videos_dir.rglob("*.mp4"))
    if not mp4s:
        print(f"No .mp4 files under {videos_dir}", file=sys.stderr)
        return 2

    print(f"Re-encoding {len(mp4s)} files...")
    tmps: list[tuple[Path, Path]] = []
    try:
        for i, mp4 in enumerate(mp4s, 1):
            tmp = mp4.with_suffix(".h264.tmp")
            print(f"[{i}/{len(mp4s)}] {mp4.relative_to(DATASET)}")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(mp4),
                    "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                    "-pix_fmt", "yuv420p",
                    "-an",
                    "-f", "mp4",
                    str(tmp),
                ],
                check=True,
            )
            tmps.append((tmp, mp4))

        print("All re-encodes succeeded; swapping in...")
        for tmp, mp4 in tmps:
            tmp.replace(mp4)
    except Exception:
        print("Failure — cleaning up temp files (originals untouched)", file=sys.stderr)
        for tmp, _ in tmps:
            tmp.unlink(missing_ok=True)
        raise

    backup = info_path.with_suffix(".json.bak")
    shutil.copy2(info_path, backup)
    info = json.loads(info_path.read_text())
    for v in info["features"].values():
        if v.get("dtype") == "video":
            v["info"]["video.codec"] = "h264"
    info_path.write_text(json.dumps(info, indent=2))
    print(f"info.json updated (backup at {backup.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
