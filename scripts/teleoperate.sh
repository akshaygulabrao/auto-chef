#!/bin/bash
source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

CAMERAS='{"top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}'

lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/cu.usbmodem58FA0963261 \
  --robot.id=auto_chef_follower \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/cu.usbmodem5A680096771 \
  --teleop.id=auto_chef_leader \
  --display_data=true \
  --fps=30
