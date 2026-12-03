"""Headless smoke and contract tests for TwoWheeledBalanceEnv."""

import math

import gymnasium as gym
import mujoco
import numpy as np

from balancia_mujoco.envs import TwoWheeledBalanceEnv


def test_gym_registration_and_spaces() -> None:
    env = gym.make("TwoWheeledBalance-v0")
    try:
        assert env.observation_space.shape == (6,)
        assert env.action_space.shape == (1,)
        obs, info = env.reset(seed=0)
        assert obs.shape == (6,)
        assert isinstance(info, dict)
    finally:
        env.close()


def test_env_steps_and_info() -> None:
    env = TwoWheeledBalanceEnv(render_mode=None)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (6,)

        for _ in range(100):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (6,)
            assert np.isfinite(reward)
            for key in ("pitch", "pitch_rate", "yaw_rate", "forward_velocity", "target_velocity", "reward_breakdown"):
                assert key in info
            if terminated or truncated:
                obs, _ = env.reset()
    finally:
        env.close()


def test_domain_randomization_and_pushes() -> None:
    env = TwoWheeledBalanceEnv(
        render_mode=None,
        randomize_target_vel=True,
        enable_pushes=True,
        randomize_domain=True,
    )
    try:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (6,)
        assert env._imu_pitch_bias != 0.0
        assert env._torque_scale != 1.0
        for _ in range(50):
            obs, _, terminated, truncated, _ = env.step(np.array([0.0], dtype=np.float32))
            assert obs.shape == (6,)
            if terminated or truncated:
                obs, _ = env.reset()
    finally:
        env.close()


def test_pitch_is_yaw_invariant() -> None:
    env = TwoWheeledBalanceEnv(render_mode=None)
    try:
        env.reset(seed=0, randomize=False)
        true_pitch = math.radians(10.0)
        yaw = math.radians(90.0)
        # Compose Rz(yaw) * Ry(true_pitch)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        cp, sp = math.cos(true_pitch / 2), math.sin(true_pitch / 2)
        quat = np.array([cy * cp, -sy * sp, cy * sp, sy * cp])
        env.data.qpos[env.base_qpos_adr + 3 : env.base_qpos_adr + 7] = quat
        mujoco.mj_forward(env.model, env.data)
        assert math.isclose(env._get_pitch(), true_pitch, abs_tol=1e-5)
    finally:
        env.close()
