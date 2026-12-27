"""Run policies on seeded scenarios and summarise the outcomes."""
import math

import numpy as np

from rocket_env import LanderEnv

# Disjoint scenario seed ranges. Training streams use seeds below TUNE_SEED0.
TUNE_SEED0 = 200_000        # heuristic gain search
VALIDATION_SEED0 = 500_000  # PPO checkpoint selection and learning curves
EVAL_SEED0 = 1_000_000      # final reported numbers only


def run_episode(env, policy, seed, record=False):
    obs, info = env.reset(seed=seed)
    policy.reset(seed)
    total, frames = 0.0, []
    wind = info["wind"]
    if record:
        frames.append(_frame(env, 0, 0))
    while True:
        obs, reward, terminated, truncated, info = env.step(policy.act(obs))
        total += reward
        if record:
            frames.append(_frame(env, info["main"], info["side"]))
        if terminated or truncated:
            break
    result = {"seed": seed, "outcome": info["outcome"], "success": info["is_success"],
              "return": total, "steps": env.steps, "fuel_left": env.fuel}
    if record:
        result.update(frames=frames, wind=wind)
    return result


def _frame(env, main, side):
    x, y, vx, vy, theta, omega = env.state
    return {"x": x, "y": y, "vx": vx, "vy": vy, "theta": theta, "fuel": env.fuel,
            "main": main, "side": side}


def run_seeds(policy, seeds):
    env = LanderEnv()
    return [run_episode(env, policy, seed) for seed in seeds]


def wilson_interval(successes, n, z=1.959964):
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n and n >= 1")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # Pin the exact endpoints, which floating point otherwise misses.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def bootstrap_mean_ci(values, resamples=10_000, seed=0):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    means = np.concatenate([
        values[rng.integers(values.size, size=(1000, values.size))].mean(axis=1)
        for _ in range(resamples // 1000)])
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def summarise(episodes):
    n = len(episodes)
    wins = sum(e["success"] for e in episodes)
    returns = [e["return"] for e in episodes]
    outcomes = {}
    for e in episodes:
        outcomes[e["outcome"]] = outcomes.get(e["outcome"], 0) + 1
    return {"episodes": n, "successes": wins, "success_rate": wins / n,
            "success_ci95_wilson": list(wilson_interval(wins, n)),
            "mean_reward": float(np.mean(returns)),
            "mean_reward_ci95_bootstrap": list(bootstrap_mean_ci(returns)),
            "mean_steps": float(np.mean([e["steps"] for e in episodes])),
            "mean_fuel_left": float(np.mean([e["fuel_left"] for e in episodes])),
            "outcomes": dict(sorted(outcomes.items()))}
