"""Launch the MuJoCo interactive viewer for the robot model (no controller)."""

import argparse

import mujoco
import mujoco.viewer

from balancia_mujoco import ASSETS_DIR
from balancia_mujoco.envs import STUDIO_SCENE_PATH, apply_studio_look


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the two-wheeled MuJoCo model.")
    parser.add_argument("--studio", action="store_true", help="Load the studio scene.")
    args = parser.parse_args()

    model_path = STUDIO_SCENE_PATH if args.studio else str(ASSETS_DIR / "two_wheeled.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    if args.studio:
        apply_studio_look(model)
    data = mujoco.MjData(model)

    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
