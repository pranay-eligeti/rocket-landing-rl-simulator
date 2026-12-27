"""Evaluate every policy on the same held-out scenario seeds.

Reads the PPO checkpoints produced by train_ppo.py, writes results/evaluation.json,
and copies the checkpoint chosen on *validation* seeds to models/ppo_policy.npz.
With --committed-only it re-scores just the committed policy and the baselines.
"""
import argparse
import json
import platform
import shutil
from pathlib import Path

import numpy as np

import rocket_env as rocket
from policies import (DEFAULT_POLICY, HeuristicPolicy, NumpyPolicy, RandomPolicy,
                      load_tuned_heuristic)
from rollout import EVAL_SEED0, bootstrap_mean_ci, run_seeds, summarise

ROOT = Path(__file__).resolve().parent
BASELINE = "heuristic_tuned"
T_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}


def paired_difference(a, b):
    """Success-rate difference a - b on identical seeds, with a paired bootstrap CI."""
    if [e["seed"] for e in a] != [e["seed"] for e in b]:
        raise ValueError("paired comparison needs identical seeds")
    diff = [int(x["success"]) - int(y["success"]) for x, y in zip(a, b)]
    return {"success_rate_difference": float(np.mean(diff)),
            "ci95_paired_bootstrap": list(bootstrap_mean_ci(diff)),
            "only_first_succeeds": diff.count(1), "only_second_succeeds": diff.count(-1)}


def across_seeds(rates):
    """Mean over training seeds with a Student-t 95% interval."""
    n = len(rates)
    mean = float(np.mean(rates))
    out = {"training_seeds": n, "mean": mean, "min": min(rates), "max": max(rates)}
    if n in T_975:
        half = T_975[n] * float(np.std(rates, ddof=1)) / n ** 0.5
        out["ci95_t"] = [mean - half, mean + half]
    return out


def environment_config():
    names = ("DT", "MAX_STEPS", "GRAVITY", "MAIN_ACCEL", "TURN_ACCEL", "FUEL_CAPACITY",
             "SIDE_BURN", "WIND_MAX", "GUST_STD", "X_LIMIT", "Y_LIMIT", "TIP_LIMIT",
             "PAD_HALF_WIDTH", "MAX_VX", "MAX_VY", "MAX_TILT", "MAX_SPIN",
             "LAND_REWARD", "CRASH_REWARD", "MAIN_COST", "SIDE_COST")
    return {name: getattr(rocket, name) for name in names}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--committed-only", action="store_true")
    p.add_argument("--out", default=str(ROOT / "results" / "evaluation.json"))
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")
    seeds = range(EVAL_SEED0, EVAL_SEED0 + args.episodes)

    policies = {"random": RandomPolicy(), "heuristic_hand": HeuristicPolicy(),
                BASELINE: load_tuned_heuristic()}
    episodes = {name: run_seeds(policy, seeds) for name, policy in policies.items()}

    trained = {}
    if not args.committed_only:
        for curve in sorted((ROOT / "results" / "training").glob("seed*.json")):
            info = json.loads(curve.read_text(encoding="utf-8"))
            checkpoint = Path(args.runs) / f"ppo_seed{info['seed']}.npz"
            if not checkpoint.exists():
                raise SystemExit(f"Missing checkpoint for seed {info['seed']}: run train_ppo.py")
            trained[info["seed"]] = (info, checkpoint)
        if not trained:
            raise SystemExit("No training runs found; use --committed-only")
    for seed, (_, checkpoint) in trained.items():
        episodes[f"ppo_seed{seed}"] = run_seeds(NumpyPolicy.load(checkpoint), seeds)

    result = {"eval_seed_start": EVAL_SEED0, "eval_episodes": args.episodes,
              "python": platform.python_version(), "numpy": np.__version__,
              "environment": environment_config()}
    if trained:
        chosen = max(trained, key=lambda s: (trained[s][0]["best_validation_success"],
                                             trained[s][0]["best_validation_reward"]))
        DEFAULT_POLICY.parent.mkdir(exist_ok=True)
        shutil.copyfile(trained[chosen][1], DEFAULT_POLICY)
        result["committed_policy_training_seed"] = chosen
        result["committed_policy_selected_by"] = "best validation success, not evaluation seeds"
    episodes["ppo_committed"] = run_seeds(NumpyPolicy.load(), seeds)

    result["policies"] = {name: summarise(eps) for name, eps in episodes.items()}
    result["vs_tuned_heuristic"] = {
        name: paired_difference(eps, episodes[BASELINE])
        for name, eps in episodes.items() if name.startswith("ppo")}
    if trained:
        names = [f"ppo_seed{s}" for s in trained]
        result["ppo_across_training_seeds"] = {
            key: across_seeds([result["policies"][n][key] for n in names])
            for key in ("success_rate", "mean_reward")}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, score in result["policies"].items():
        low, high = score["success_ci95_wilson"]
        print(f"{name:<18} success {score['success_rate']:6.1%} [{low:.1%}, {high:.1%}]  "
              f"reward {score['mean_reward']:7.2f}  {score['outcomes']}")


if __name__ == "__main__":
    main()
