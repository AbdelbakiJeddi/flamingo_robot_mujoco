"""Tests for exporting SB3 PPO policies to ESP32 C headers."""

from pathlib import Path

from stable_baselines3 import PPO

from balancia_mujoco import PROJECT_ROOT
from balancia_mujoco.deploy import export_policy_to_c_header
from balancia_mujoco.envs import TwoWheeledBalanceEnv


def test_export_policy_to_c_header(tmp_path: Path) -> None:
    env = TwoWheeledBalanceEnv(render_mode=None)
    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=8,
            policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}},
            device="cpu",
        )
        model_path = tmp_path / "dummy_ppo.zip"
        header_path = tmp_path / "policy_net.h"
        model.save(str(model_path))

        export_policy_to_c_header(model_path, header_path)
        text = header_path.read_text()

        assert "#define NN_INPUT_DIM  6" in text
        assert "#define NN_OUTPUT_DIM 1" in text
        assert "Architecture     : [6, 16, 16] -> 1" in text
        assert "W0[16][6]" in text
        assert "W1[16][16]" in text
        assert "W2[1][16]" in text
        assert "policy_predict" in text
    finally:
        env.close()


def test_latest_checkpoint_matches_6d_16x16_contract(tmp_path: Path) -> None:
    latest = PROJECT_ROOT / "trained_models" / "ppo_balance_latest.zip"
    if not latest.exists():
        return

    header_path = tmp_path / "policy_net.h"
    export_policy_to_c_header(latest, header_path)
    text = header_path.read_text()
    assert "#define NN_INPUT_DIM  6" in text
    assert "#define NN_OUTPUT_DIM 1" in text
    assert "Architecture     : [6, 16, 16] -> 1" in text
