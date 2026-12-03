"""Physics parity tests between the plain and studio MuJoCo scenes."""

import numpy as np

from balancia_mujoco.envs import STUDIO_SCENE_PATH, TwoWheeledBalanceEnv, apply_studio_look


def test_studio_scene_preserves_physics_parity() -> None:
    plain = TwoWheeledBalanceEnv(render_mode=None)
    studio = TwoWheeledBalanceEnv(render_mode=None, model_path=STUDIO_SCENE_PATH)
    apply_studio_look(studio.model)

    try:
        obs_plain, _ = plain.reset(seed=7, randomize=False)
        obs_studio, _ = studio.reset(seed=7, randomize=False)
        np.testing.assert_allclose(obs_plain, obs_studio, atol=1e-7)

        rng = np.random.default_rng(7)
        for _ in range(100):
            action = rng.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
            obs_plain, r_p, term_p, trunc_p, _ = plain.step(action)
            obs_studio, r_s, term_s, trunc_s, _ = studio.step(action)
            np.testing.assert_allclose(obs_plain, obs_studio, atol=1e-7)
            assert np.isclose(r_p, r_s, atol=1e-7)
            assert term_p == term_s
            assert trunc_p == trunc_s
            if term_p or trunc_p:
                break
    finally:
        plain.close()
        studio.close()
