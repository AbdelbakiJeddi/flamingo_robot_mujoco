"""
Load a trained PPO model and watch it balance, drive, and recover from pushes in MuJoCo.

Interactive Keyboard Controls (click on the MuJoCo viewer window):
    UP / DOWN    : increase / decrease forward speed command (m/s)
    LEFT / RIGHT : turn left / right (yaw rate, rad/s)
    ENTER        : stop (reset speed and turn targets to 0)
    SPACE or P   : deliver a strong impulse push to test live recovery
    R            : reset robot state
    Ctrl+C       : quit

Usage:
    python scripts/play_rl.py
    python scripts/play_rl.py --studio
    python scripts/play_rl.py --balance-only
    python scripts/play_rl.py --model trained_models/ppo_balance_latest.zip --enable-pushes
"""

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from balancia_mujoco import PROJECT_ROOT
from balancia_mujoco.envs import STUDIO_SCENE_PATH, TwoWheeledBalanceEnv, apply_studio_look

# GLFW key codes
KEY_SPACE = 32
KEY_ENTER = 257
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265
KEY_P = 80
KEY_R = 82

SPEED_STEP = 0.05
TURN_STEP = 0.25
MAX_SPEED = 0.5
MAX_TURN = 1.5

# Navigation controllers wrapped around the balance-only policy.
# Steering: yaw-rate P-loop on the left/right torque difference (pitch-neutral).
YAW_KP = 0.1            # N*m per rad/s of yaw-rate error (0.2 made wheels chatter)
YAW_TORQUE_MAX = 0.5    # N*m
YAW_LPF = 0.2           # low-pass on yaw torque (0..1, smaller = smoother)
# Driving: velocity PI-loop -> small lean setpoint, fed to the policy as a
# pitch offset. The policy balances around that lean, so the robot rolls.
VEL_KP = 1.0            # rad of lean per m/s of speed error
VEL_KI = 1.0
VEL_I_MAX = 0.3
LEAN_MAX = 0.2          # rad (~11 deg)


def policy_obs(obs, lean):
    """Obs as the balance policy expects it while navigating.

    - Wheel speeds averaged: training never saw left != right, so raw values
      during a turn are out-of-distribution and make the policy fall.
    - Pitch shifted by the lean setpoint from the velocity loop.
    """
    o = obs.copy()
    o[3] = o[4] = 0.5 * (o[3] + o[4])
    o[0] -= lean
    return o

running = True
manual_push_triggered = False
reset_triggered = False


def handle_sigint(signum, frame):
    global running
    running = False


def main():
    global manual_push_triggered, reset_triggered

    parser = argparse.ArgumentParser(description="Watch Trained RL Policy with Interactive Controls")
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "trained_models" / "ppo_balance_latest.zip"),
        help="Path to trained PPO model .zip",
    )
    parser.add_argument("--target-vel", type=float, default=0.0,
                        help="Initial forward velocity command (m/s).")
    parser.add_argument("--target-yaw-rate", type=float, default=0.0,
                        help="Initial yaw rate command (rad/s).")
    parser.add_argument("--enable-pushes", action="store_true", default=False,
                        help="Enable continuous random background pushes.")
    parser.add_argument("--randomize-domain", action="store_true", default=False,
                        help="Enable full domain randomization during play.")
    parser.add_argument("--randomize-imu", action="store_true", default=False,
                        help="Enable IMU pitch & gyro bias drift.")
    parser.add_argument("--randomize-torque", action="store_true", default=False,
                        help="Enable motor torque scaling variations.")
    parser.add_argument("--randomize-latency", action="store_true", default=False,
                        help="Enable random action latency buffer (0-20ms).")
    parser.add_argument("--action-delay-steps", type=int, default=0,
                        help="Fixed action latency delay in steps (1 step = 10ms).")
    parser.add_argument("--balance-only", action="store_true", default=False,
                        help="Pure policy: no arrow-key drive/turn loops, raw obs to the policy.")
    parser.add_argument("--studio", action="store_true", default=False,
                        help="Use the studio presentation scene (new floor + background).")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_sigint)

    if not Path(args.model).exists():
        print(f"Error: Model checkpoint '{args.model}' not found.")
        print("Please train a model first with: python scripts/train_rl.py")
        sys.exit(1)

    print(f"Loading model from {args.model} ...")
    model = PPO.load(args.model)

    env = TwoWheeledBalanceEnv(
        render_mode=None,  # We manage the viewer loop directly with key callbacks
        randomize_target_vel=False,
        enable_pushes=args.enable_pushes,
        randomize_domain=args.randomize_domain,
        randomize_imu=args.randomize_imu,
        randomize_torque=args.randomize_torque,
        randomize_latency=args.randomize_latency,
        action_delay_steps=args.action_delay_steps,
        model_path=STUDIO_SCENE_PATH if args.studio else None,
    )
    if args.studio:
        apply_studio_look(env.model)

    cmd_speed = args.target_vel
    cmd_yaw = args.target_yaw_rate
    vel_i = 0.0

    def key_callback(keycode):
        nonlocal cmd_speed, cmd_yaw
        global manual_push_triggered, reset_triggered

        if keycode == KEY_UP:
            cmd_speed = float(np.clip(cmd_speed + SPEED_STEP, -MAX_SPEED, MAX_SPEED))
        elif keycode == KEY_DOWN:
            cmd_speed = float(np.clip(cmd_speed - SPEED_STEP, -MAX_SPEED, MAX_SPEED))
        elif keycode == KEY_LEFT:
            cmd_yaw = float(np.clip(cmd_yaw + TURN_STEP, -MAX_TURN, MAX_TURN))
        elif keycode == KEY_RIGHT:
            cmd_yaw = float(np.clip(cmd_yaw - TURN_STEP, -MAX_TURN, MAX_TURN))
        elif keycode == KEY_ENTER:
            cmd_speed = 0.0
            cmd_yaw = 0.0
        elif keycode in (KEY_SPACE, KEY_P):
            manual_push_triggered = True
        elif keycode == KEY_R:
            reset_triggered = True

    obs, _ = env.reset()

    print("\n=======================================================")
    print("  Two-Wheeled Robot - Balance & Drive Controller")
    print("=======================================================")
    print("Click inside the MuJoCo viewer window and use:")
    print("  UP / DOWN     : Forward / Backward speed command (m/s)")
    print("  LEFT / RIGHT  : Turn left / right (yaw rate, rad/s)")
    print("  ENTER         : Stop (speed and turn to 0)")
    print("  SPACE / P     : Push the robot with a hard impulse shock!")
    print("  R             : Reset robot")
    print("  Ctrl+C        : Quit")
    print("=======================================================\n")

    try:
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_callback) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.0, 0.0, 0.05]
            viewer.cam.distance = 0.8
            viewer.cam.azimuth = 45
            viewer.cam.elevation = -25

            while running and viewer.is_running():
                step_start = time.time()

                if reset_triggered:
                    reset_triggered = False
                    obs, _ = env.reset()
                    vel_i = 0.0

                # Manual push injection from user keystroke
                if manual_push_triggered:
                    manual_push_triggered = False
                    # Realistic impulse shock (matching training distribution)
                    push_angle = np.random.uniform(0, 2 * np.pi)
                    push_mag = 8.0  # 8.0 N hard impulse
                    fx = push_mag * np.cos(push_angle)
                    fy = push_mag * np.sin(push_angle)
                    tz = np.random.uniform(-0.25, 0.25)
                    env._push_remaining_steps = 5  # 50 ms impulse pulse
                    env._active_push_force = np.array([fx, fy, 0.0, 0.0, 0.0, tz], dtype=np.float64)
                    print(f"\n[PUSH] Applied {push_mag:.1f}N hard impulse disturbance!")

                # Speed command ramps inside the env, same as in training.
                env._target_vel_goal = cmd_speed

                # Each loop runs only while its command is active; standing
                # still = pure policy, which is jitter-free.
                # Velocity PI loop -> lean setpoint for the policy.
                if cmd_speed != 0.0 or abs(env.target_vel) > 1e-3:
                    vel_err = env.target_vel - env._get_forward_speed()
                    vel_i = float(np.clip(vel_i + vel_err * env.dt, -VEL_I_MAX, VEL_I_MAX))
                    lean = float(np.clip(VEL_KP * vel_err + VEL_KI * vel_i, -LEAN_MAX, LEAN_MAX))
                else:
                    vel_i = 0.0
                    lean = 0.0

                # Yaw-rate P loop -> smoothed differential wheel torque.
                if cmd_yaw != 0.0:
                    yaw_target = float(np.clip(
                        YAW_KP * (cmd_yaw - env._get_yaw_rate()), -YAW_TORQUE_MAX, YAW_TORQUE_MAX
                    ))
                else:
                    yaw_target = 0.0
                env.yaw_torque += YAW_LPF * (yaw_target - env.yaw_torque)

                if args.balance_only:
                    # Exactly as in training: no navigation loops, raw obs.
                    env._target_vel_goal = 0.0
                    env.yaw_torque = 0.0
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    action, _ = model.predict(policy_obs(obs, lean), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                viewer.sync()

                push_str = " [BEING PUSHED!]" if info["is_being_pushed"] else ""
                print(
                    f"\rpitch={np.degrees(info['pitch']):+5.1f}° | "
                    f"v={info.get('forward_velocity', 0.0):+5.2f}/{cmd_speed:+4.2f} m/s | "
                    f"yaw={info['yaw_rate']:+5.2f}/{cmd_yaw:+4.2f} rad/s{push_str}   ",
                    end="",
                    flush=True,
                )

                if terminated:
                    print("\nRobot tipped past limit! Resetting...")
                    obs, _ = env.reset()
                    vel_i = 0.0

                remaining = env.dt - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        print("\nClosing...")
        env.close()
        threading.Timer(1.0, lambda: os._exit(0)).start()


if __name__ == "__main__":
    main()