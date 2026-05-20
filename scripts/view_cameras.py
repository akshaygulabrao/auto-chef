#!/usr/bin/env python3
"""Open all cameras and show them in a grid, each labeled with its index.

Press 'q' to quit.
"""
import sys

import cv2
import numpy as np


def main() -> int:
    caps = []
    for idx in range(8):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            caps.append((idx, cap))
        else:
            cap.release()

    if not caps:
        print("No cameras detected.", file=sys.stderr)
        return 1

    print(f"Showing {len(caps)} cameras. Press 'q' in the window to quit.")
    while True:
        tiles = []
        for idx, cap in caps:
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((360, 480, 3), dtype=np.uint8)
            tile = cv2.resize(frame, (480, 360))
            cv2.putText(tile, f"idx {idx}", (12, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            tiles.append(tile)
        # Pad to even count
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]
        grid = np.vstack(rows)
        cv2.imshow("Cameras (press q to quit)", grid)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for _, cap in caps:
        cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
