import json

import numpy as np
import pytest

import grid_study
from demo import center_heuristic, play, scenarios
from evaluate import across_seeds, environment_config, paired_difference
from policies import (ROOT, HeuristicPolicy, NumpyPolicy, RandomPolicy, load_tuned_heuristic)
from rocket_env import ACTIONS
from rollout import (EVAL_SEED0, TUNE_SEED0, VALIDATION_SEED0, bootstrap_mean_ci, run_seeds,
                     summarise, wilson_interval)

SEEDS = range(EVAL_SEED0, EVAL_SEED0 + 100)


def committed_results():
    return json.loads((ROOT / "results" / "evaluation.json").read_text(encoding="utf-8"))


def test_seed_ranges_are_disjoint():
    results = committed_results()
    assert 100_000 <= TUNE_SEED0 < VALIDATION_SEED0 < EVAL_SEED0
    gains = json.loads((ROOT / "results" / "heuristic_gains.json").read_text(encoding="utf-8"))
    last_tuning = (TUNE_SEED0 + gains["generations"] * gains["episodes_per_candidate"] + 1000)
    assert last_tuning <= VALIDATION_SEED0
    assert results["eval_seed_start"] == EVAL_SEED0


def test_wilson_and_bootstrap_intervals():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(2, 1)
    low, high = bootstrap_mean_ci([0.0, 1.0] * 100)
    assert low < 0.5 < high
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])


def test_paired_and_across_seed_statistics():
    a = [{"seed": 1, "success": True}, {"seed": 2, "success": True}]
    b = [{"seed": 1, "success": False}, {"seed": 2, "success": True}]
    diff = paired_difference(a, b)
    assert diff["success_rate_difference"] == 0.5 and diff["only_first_succeeds"] == 1
    with pytest.raises(ValueError):
        paired_difference(a, b[::-1])
    summary = across_seeds([0.8, 0.9, 1.0])
    assert summary["mean"] == pytest.approx(0.9)
    assert summary["ci95_t"][0] < 0.9 < summary["ci95_t"][1]


def test_baselines_are_reproducible_and_ordered():
    random_eps = run_seeds(RandomPolicy(), SEEDS)
    assert random_eps == run_seeds(RandomPolicy(), SEEDS)
    tuned = run_seeds(load_tuned_heuristic(), SEEDS)
    hand = run_seeds(HeuristicPolicy(), SEEDS)
    rates = [summarise(e)["success_rate"] for e in (random_eps, hand, tuned)]
    assert rates[0] < 0.05 < rates[1] < rates[2]


def test_numpy_policy_picks_largest_logit():
    weights = {"w1": np.zeros((2, 8)), "b1": np.zeros(2), "w2": np.zeros((2, 2)),
               "b2": np.zeros(2), "w3": np.zeros((len(ACTIONS), 2)),
               "b3": np.arange(len(ACTIONS), dtype=float)}
    assert NumpyPolicy(weights).act(np.zeros(8, dtype=np.float32)) == len(ACTIONS) - 1


def test_committed_policy_matches_reported_results():
    """Guards against the environment or the policy drifting away from the README."""
    results = committed_results()
    assert results["environment"] == environment_config()
    reported = results["policies"]["ppo_committed"]["success_rate"]
    measured = summarise(run_seeds(NumpyPolicy.load(), SEEDS))["success_rate"]
    assert measured == pytest.approx(reported, abs=0.06)


def test_grid_dynamic_programming_is_an_upper_bound():
    held_out = list(scenarios(1200, 1301))
    optimal = grid_study.score(grid_study.optimal_policy, held_out)["successes"]
    assert optimal >= sum(play(s, center_heuristic)[1] for s in held_out)
    assert grid_study.success_probability(0, 1) == pytest.approx(0.70)
