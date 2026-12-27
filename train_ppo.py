"""Train PPO (stable-baselines3) on the lander for one training seed.

Writes the checkpoint with the best validation success rate (ties: mean reward)
as a small NumPy file, plus the learning curve as JSON.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from policies import NumpyPolicy
from rocket_env import LanderEnv
from rollout import VALIDATION_SEED0, run_seeds, summarise

ROOT = Path(__file__).resolve().parent
HYPERPARAMETERS = dict(n_steps=512, batch_size=256, n_epochs=10, gamma=0.995,
                       gae_lambda=0.95, ent_coef=0.01, clip_range=0.2)
LEARNING_RATE = 1e-3  # decays linearly to zero
NET_ARCH = [64, 64]
N_ENVS = 8


def actor_weights(model):
    """Extract the actor MLP so inference needs only NumPy."""
    pi = model.policy.mlp_extractor.policy_net
    layers = (pi[0], pi[2], model.policy.action_net)
    weights = {}
    for i, layer in enumerate(layers, 1):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy().copy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy().copy()
    return weights


class Validate(BaseCallback):
    def __init__(self, every, episodes, checkpoint):
        super().__init__()
        self.every, self.checkpoint = every, checkpoint
        self.seeds = range(VALIDATION_SEED0, VALIDATION_SEED0 + episodes)
        self.curve, self.best, self.next_at = [], (-1.0, -np.inf), every
        self.start = time.time()

    def evaluate(self):
        weights = actor_weights(self.model)
        result = summarise(run_seeds(NumpyPolicy(weights), self.seeds))
        row = {"timesteps": self.num_timesteps, "success_rate": result["success_rate"],
               "mean_reward": result["mean_reward"], "seconds": round(time.time() - self.start, 1)}
        self.curve.append(row)
        if (row["success_rate"], row["mean_reward"]) > self.best:
            self.best = (row["success_rate"], row["mean_reward"])
            np.savez_compressed(self.checkpoint, **weights)
            self.model.save(self.checkpoint.with_suffix(".zip"))
        print(f"{row['timesteps']:>9} success {row['success_rate']:.3f} "
              f"reward {row['mean_reward']:.2f}", flush=True)

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next_at:
            self.evaluate()
            self.next_at += self.every

    def _on_training_end(self):
        self.evaluate()


def train(seed, timesteps, out_dir, eval_every=100_000, eval_episodes=200):
    if seed < 0 or seed > 99 or timesteps < 1:
        raise ValueError("seed must be in 0..99 and timesteps positive")
    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(LanderEnv, n_envs=N_ENVS, seed=seed * 1000, vec_env_cls=DummyVecEnv)
    model = PPO("MlpPolicy", env, seed=seed, device="cpu",
                learning_rate=lambda remaining: LEARNING_RATE * remaining,
                policy_kwargs={"net_arch": NET_ARCH}, **HYPERPARAMETERS)
    callback = Validate(eval_every, eval_episodes, out_dir / f"ppo_seed{seed}.npz")
    model.learn(total_timesteps=timesteps, callback=callback)
    np.savez_compressed(out_dir / f"ppo_seed{seed}_final.npz", **actor_weights(model))
    return callback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=3_000_000)
    p.add_argument("--out", default=str(ROOT / "runs"))
    p.add_argument("--curve-dir", default=str(ROOT / "results" / "training"))
    args = p.parse_args()
    start = time.time()
    callback = train(args.seed, args.timesteps, args.out)
    curve_dir = Path(args.curve_dir)
    curve_dir.mkdir(parents=True, exist_ok=True)
    (curve_dir / f"seed{args.seed}.json").write_text(json.dumps({
        "seed": args.seed, "requested_timesteps": args.timesteps, "n_envs": N_ENVS,
        "net_arch": NET_ARCH, "learning_rate_initial_linear_decay": LEARNING_RATE,
        **HYPERPARAMETERS,
        "validation_seed_start": VALIDATION_SEED0, "validation_episodes": len(callback.seeds),
        "best_validation_success": callback.best[0], "best_validation_reward": callback.best[1],
        "wall_seconds": round(time.time() - start, 1), "curve": callback.curve},
        indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
