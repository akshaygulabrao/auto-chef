"""Quick connection probe: try to ping each expected motor ID (1-6) on a port.

Reports which IDs respond. Useful to know if motors need IDs assigned before
attempting full calibration.
"""

import sys

from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors import Motor, MotorNormMode

SO101_MODEL = "sts3215"

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def probe(port: str) -> None:
    motors = {
        name: Motor(id=i + 1, model=SO101_MODEL, norm_mode=MotorNormMode.RANGE_M100_100)
        for i, name in enumerate(JOINT_NAMES)
    }
    bus = FeetechMotorsBus(port=port, motors=motors)
    print(f"Opening bus on {port} ...")
    bus.connect(handshake=False)
    print("Bus opened. Scanning IDs 1-6 ...")
    found = []
    for name, motor in motors.items():
        try:
            present = bus.ping(motor.id, num_retry=2, raise_on_error=False)
            if present:
                found.append((motor.id, name))
                print(f"  id={motor.id} ({name}): OK")
            else:
                print(f"  id={motor.id} ({name}): no response")
        except Exception as e:
            print(f"  id={motor.id} ({name}): error {e!r}")
    bus.disconnect()
    print(f"\nResult: {len(found)}/6 motors responded.")
    if len(found) == 6:
        print("All motors present with expected IDs — ready to calibrate.")
    elif len(found) == 0:
        print("No motors responded. Check power, USB cable, and that motors are wired.")
    else:
        print("Partial response — motor IDs likely need assignment via lerobot-setup-motors.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python probe_motors.py <PORT>")
        sys.exit(1)
    probe(sys.argv[1])
