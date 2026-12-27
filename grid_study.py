"""Follow-up on the original toy grid (demo.py rules unchanged).

1. Dynamic programming gives the best success rate any policy can reach there.
2. Q-learning with a visit-count step size is compared with the original
   constant-step learner, both on the original held-out scenarios.
"""
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

import demo
from rollout import wilson_interval

ROOT = Path(__file__).resolve().parent
DRIFT_PROBABILITY = {-1: 0.15, 0: 0.70, 1: 0.15}  # weights used by demo.scenarios
HELD_OUT_SEED, HELD_OUT_COUNT = 1301, 1200


@lru_cache(maxsize=None)
def success_probability(x, ticks):
    """Exact optimal probability of finishing centred from (x, ticks)."""
    return max(action_value(x, ticks, a) for a in demo.ACTIONS)


def action_value(x, ticks, action):
    total = 0.0
    for drift, probability in DRIFT_PROBABILITY.items():
        new = x + action + drift
        if abs(new) <= demo.SPAN:
            total += probability * (new == 0 if ticks == 1 else success_probability(new, ticks - 1))
    return total


def optimal_policy(state):
    x, ticks = state
    return max(demo.ACTIONS, key=lambda a: action_value(x, ticks, a))


def train_visit_count(episodes, seed):
    """Q-learning, step size 1/n^0.7, undiscounted, decaying epsilon."""
    q, visits = {}, {}
    rng = random.Random(seed + 1)
    for i, scenario in enumerate(demo.scenarios(episodes, seed)):
        epsilon = max(0.1, 1 - i / episodes)
        state = (scenario.offset, demo.TICKS)
        for drift in scenario.drift:
            action = (rng.choice(demo.ACTIONS) if rng.random() < epsilon
                      else demo.best_action(q, state))
            new, reward, done, _ = demo.step(state, action, drift)
            values = q.setdefault(state, [0.0] * len(demo.ACTIONS))
            index = demo.ACTIONS.index(action)
            visits[state, action] = visits.get((state, action), 0) + 1
            target = reward if done else reward + max(q.get(new, (0.0,) * len(demo.ACTIONS)))
            values[index] += (target - values[index]) / visits[state, action] ** 0.7
            state = new
            if done:
                break
    return q


def score(policy, scenarios):
    wins = sum(demo.play(s, policy)[1] for s in scenarios)
    n = len(scenarios)
    return {"successes": wins, "episodes": n, "success_rate": wins / n,
            "success_ci95_wilson": list(wilson_interval(wins, n))}


def main(episodes=200_000, seeds=(13, 14, 15, 16, 17)):
    held_out = list(demo.scenarios(HELD_OUT_COUNT, HELD_OUT_SEED))
    original_q = [demo.train(12_000, s)[0] for s in seeds]
    new_q = [train_visit_count(episodes, s) for s in seeds]
    starts = [x for x in range(-4, 5) if x]
    result = {
        "held_out_seed": HELD_OUT_SEED, "held_out_episodes": HELD_OUT_COUNT,
        "optimal_expected_success": float(np.mean([success_probability(x, demo.TICKS)
                                                   for x in starts])),
        "optimal_on_held_out": score(optimal_policy, held_out),
        "center_heuristic": score(demo.center_heuristic, held_out),
    }
    for label, tables, count in (("q_original_12k", original_q, 12_000),
                                 ("q_visit_count", new_q, episodes)):
        scores = [score(lambda st, q=q: demo.best_action(q, st), held_out) for q in tables]
        rates = [s["success_rate"] for s in scores]
        result[label] = {"train_episodes": count, "training_seeds": list(seeds),
                         "success_rates": rates, "mean_success_rate": float(np.mean(rates))}
    out = ROOT / "results" / "grid_study.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
