"""Real PPO smoke test; skipped where stable-baselines3 is not installed (e.g. CI)."""
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("torch")

from stable_baselines3 import PPO  # noqa: E402

from policies import NumpyPolicy  # noqa: E402
from rocket_env import LanderEnv  # noqa: E402
from train_ppo import train  # noqa: E402


def test_short_training_run_and_numpy_export_parity(tmp_path):
    callback = train(1, 4096, tmp_path, eval_every=4096, eval_episodes=3)
    assert callback.curve and 0.0 <= callback.curve[-1]["success_rate"] <= 1.0
    model = PPO.load(tmp_path / "ppo_seed1.zip", device="cpu")
    exported = NumpyPolicy.load(tmp_path / "ppo_seed1.npz")
    env = LanderEnv()
    for seed in range(30):
        obs, _ = env.reset(seed=seed)
        assert exported.act(obs) == int(model.predict(np.asarray(obs), deterministic=True)[0])


def test_invalid_training_arguments(tmp_path):
    with pytest.raises(ValueError):
        train(100, 10, tmp_path)
