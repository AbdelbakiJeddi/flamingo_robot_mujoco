"""
Export a trained Stable-Baselines3 PPO policy to a standalone C/C++ header
for ESP32 / ESP32-S3 / Arduino deployment.

Usage:
    python scripts/export_to_esp32.py
    python scripts/export_to_esp32.py --model trained_models/ppo_balance_latest.zip
"""

import argparse
from pathlib import Path

from balancia_mujoco import PROJECT_ROOT
from balancia_mujoco.deploy import export_policy_to_c_header


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained PPO policy to C/C++ header for ESP32")
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "trained_models" / "ppo_balance_latest.zip"),
        help="Path to trained PPO .zip file",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "firmware" / "balancia_esp32_s3_zero"),
        help="Directory to save policy_net.h",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    output_file = Path(args.output_dir) / "policy_net.h"
    export_policy_to_c_header(model_path, output_file)


if __name__ == "__main__":
    main()
