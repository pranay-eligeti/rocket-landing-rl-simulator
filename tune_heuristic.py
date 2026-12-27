"""Tune the heuristic gains with the cross-entropy method on tuning seeds only."""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from policies import HAND_GAINS, TUNED_GAINS, HeuristicPolicy
from rollout import TUNE_SEED0, run_seeds

NAMES = list(HAND_GAINS)


def score(job):
    vector, seeds = job
    episodes = run_seeds(HeuristicPolicy(dict(zip(NAMES, vector))), seeds)
    # Success rate first; mean return only breaks ties.
    return (np.mean([e["success"] for e in episodes])
            + 1e-3 * np.mean([e["return"] for e in episodes]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--population", type=int, default=64)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    start = time.time()
    rng = np.random.default_rng(args.seed)
    mean = np.array([HAND_GAINS[n] for n in NAMES], dtype=float)
    std = mean * 0.6 + 0.02
    best_vector, best_score, history = mean.copy(), -np.inf, []
    with Pool(args.workers) as pool:
        for generation in range(args.generations):
            # A fresh block of tuning seeds per generation limits overfitting.
            first = TUNE_SEED0 + generation * args.episodes
            seeds = range(first, first + args.episodes)
            population = np.abs(rng.normal(mean, std, (args.population, len(NAMES))))
            population[0] = mean
            scores = np.array(pool.map(score, [(v, seeds) for v in population]))
            elite = population[np.argsort(scores)[-args.population // 8:]]
            mean, std = elite.mean(axis=0), elite.std(axis=0) + 0.005
            history.append(float(scores.max()))
            print(f"generation {generation:2d} best {scores.max():.3f}", flush=True)
        # Final choice between the start point and the search mean on new tuning seeds.
        first = TUNE_SEED0 + args.generations * args.episodes
        seeds = range(first, first + 1000)
        finalists = [np.array([HAND_GAINS[n] for n in NAMES]), mean]
        finals = pool.map(score, [(v, seeds) for v in finalists])
    best_vector = finalists[int(np.argmax(finals))]
    TUNED_GAINS.parent.mkdir(exist_ok=True)
    TUNED_GAINS.write_text(json.dumps({
        "method": "cross-entropy method on tuning seeds only",
        "tuning_seed_start": TUNE_SEED0, "generations": args.generations,
        "population": args.population, "episodes_per_candidate": args.episodes,
        "search_rng_seed": args.seed, "seconds": round(time.time() - start, 1),
        "hand_score": float(finals[0]), "tuned_score": float(finals[1]),
        "generation_best_scores": history,
        "gains": {n: float(v) for n, v in zip(NAMES, best_vector)}}, indent=2) + "\n",
        encoding="utf-8")
    print(f"hand {finals[0]:.3f} tuned {finals[1]:.3f} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
