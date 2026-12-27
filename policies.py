"""Baselines and dependency-light inference for the trained policy.

Every policy is used as ``policy.reset(seed)`` then ``policy.act(observation)``,
so all of them see exactly the same information as the learned agent.
"""
import json
from pathlib import Path

import numpy as np

from rocket_env import ACTIONS, DT, OBS_SCALE, PAD_HALF_WIDTH

ROOT = Path(__file__).resolve().parent
DEFAULT_POLICY = ROOT / "models" / "ppo_policy.npz"
TUNED_GAINS = ROOT / "results" / "heuristic_gains.json"
ACTION_INDEX = {pair: i for i, pair in enumerate(ACTIONS)}


class RandomPolicy:
    def reset(self, seed):
        self.rng = np.random.default_rng([seed, 1])

    def act(self, obs):
        return int(self.rng.integers(len(ACTIONS)))


# Gains chosen by hand before any tuning.
HAND_GAINS = {
    "kx": 0.3, "ki": 0.02, "vx_max": 1.5, "kvx": 0.25, "tilt_max": 0.3,
    "kp": 3.0, "kd": 3.0, "deadband": 0.1, "kh": 0.3, "vy_min": 0.5,
    "vy_max": 2.0, "level_height": 1.0, "hold_height": 3.0,
}


class HeuristicPolicy:
    """Cascaded feedback controller: position -> velocity -> tilt -> thrusters.

    It keeps an integral of horizontal error to counter the hidden wind.
    """

    def __init__(self, gains=None):
        self.g = dict(HAND_GAINS if gains is None else gains)

    def reset(self, seed=0):
        self.integral = 0.0

    def act(self, obs):
        g = self.g
        x, y, vx, vy, theta, omega = (float(v) * s for v, s in zip(obs[:6], OBS_SCALE))
        self.integral = min(20.0, max(-20.0, self.integral + x * DT))
        vx_target = -g["kx"] * x - g["ki"] * self.integral
        vx_target = min(g["vx_max"], max(-g["vx_max"], vx_target))
        limit = g["tilt_max"] if y > g["level_height"] else min(g["tilt_max"], 0.1)
        tilt = min(limit, max(-limit, g["kvx"] * (vx_target - vx)))
        turn = g["kp"] * (tilt - theta) - g["kd"] * omega
        side = 1 if turn > g["deadband"] else -1 if turn < -g["deadband"] else 0
        vy_target = -min(g["vy_max"], max(g["vy_min"], g["kh"] * y))
        if abs(x) > PAD_HALF_WIDTH and y < g["hold_height"]:
            vy_target = 0.0  # hold altitude until over the pad
        return ACTION_INDEX[(int(vy < vy_target), side)]


def load_tuned_heuristic(path=TUNED_GAINS):
    return HeuristicPolicy(json.loads(Path(path).read_text(encoding="utf-8"))["gains"])


class NumpyPolicy:
    """Deterministic forward pass of the exported PPO actor (two tanh layers)."""

    def __init__(self, weights):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

    @classmethod
    def load(cls, path=DEFAULT_POLICY):
        with np.load(path, allow_pickle=False) as data:
            return cls({k: data[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")})

    def reset(self, seed=0):
        pass

    def logits(self, obs):
        w = self.w
        h = np.tanh(w["w1"] @ obs + w["b1"])
        h = np.tanh(w["w2"] @ h + w["b2"])
        return w["w3"] @ h + w["b3"]

    def act(self, obs):
        return int(np.argmax(self.logits(obs)))
