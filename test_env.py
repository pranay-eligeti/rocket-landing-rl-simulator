import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import rocket_env as rocket
from rocket_env import LanderEnv

COAST, MAIN, LEFT, RIGHT = 0, 1, 2, 3


def make(state=None, seed=0):
    env = LanderEnv()
    env.reset(seed=seed)
    env.wind = 0.0
    env.gusts = [0.0] * rocket.MAX_STEPS
    if state is not None:
        env.state = list(state)
    return env


def test_gymnasium_api_contract():
    check_env(LanderEnv(), skip_render_check=True)


def test_scenario_depends_only_on_seed_not_on_actions():
    a, b, other = LanderEnv(), LanderEnv(), LanderEnv()
    obs_a, _ = a.reset(seed=5)
    obs_b, _ = b.reset(seed=5)
    other.reset(seed=6)
    assert np.array_equal(obs_a, obs_b)
    a.step(MAIN)
    b.step(COAST)
    assert a.wind == b.wind and a.gusts == b.gusts
    assert a.gusts != other.gusts


def test_gravity_thrust_and_rotation_directions():
    env = make((0, 10, 0, 0, 0, 0))
    env.step(COAST)
    assert env.state[3] == pytest.approx(-rocket.GRAVITY * rocket.DT)
    env = make((0, 10, 0, 0, 0, 0))
    env.step(MAIN)
    assert env.state[3] == pytest.approx((rocket.MAIN_ACCEL - rocket.GRAVITY) * rocket.DT)
    env = make((0, 10, 0, 0, 0.3, 0))
    env.step(MAIN)
    assert env.state[2] == pytest.approx(rocket.MAIN_ACCEL * math.sin(0.3) * rocket.DT)
    env = make((0, 10, 0, 0, 0, 0))
    env.step(RIGHT)
    assert env.state[4] > 0 and env.state[5] > 0
    env = make((0, 10, 0, 0, 0, 0))
    env.step(LEFT)
    assert env.state[4] < 0


def test_empty_tank_disables_engines():
    env = make((0, 10, 0, 0, 0, 0))
    env.fuel = 0.0
    _, _, _, _, info = env.step(MAIN)
    assert info["main"] == 0 and env.state[3] < 0 and env.fuel == 0.0


def test_soft_centred_touchdown_succeeds_with_positive_reward():
    env = make((0.2, 0.02, 0.0, -0.5, 0.0, 0.0))
    _, reward, terminated, truncated, info = env.step(COAST)
    assert terminated and not truncated
    assert info["outcome"] == "landed" and info["is_success"]
    assert reward > rocket.LAND_REWARD - 1


@pytest.mark.parametrize("state", [
    (3.0, 0.02, 0.0, -0.5, 0.0, 0.0),   # off the pad
    (0.0, 0.02, 0.8, -0.5, 0.0, 0.0),   # sideways too fast
    (0.0, 0.05, 0.0, -2.0, 0.0, 0.0),   # descending too fast
    (0.0, 0.02, 0.0, -0.5, 0.3, 0.0),   # tilted
    (0.0, 0.02, 0.0, -0.5, 0.0, 0.6),   # spinning
])
def test_each_touchdown_violation_crashes(state):
    env = make(state)
    _, reward, terminated, _, info = env.step(COAST)
    assert terminated and info["outcome"] == "crashed" and not info["is_success"]
    assert reward < 0


def test_out_of_bounds_and_timeout():
    env = make((rocket.X_LIMIT - 0.01, 10, 5, 0, 0, 0))
    assert env.step(COAST)[4]["outcome"] == "out_of_bounds"
    env = make((0, 10, 0, 0, 0, 0))
    env.steps = rocket.MAX_STEPS - 1
    _, reward, terminated, _, info = env.step(COAST)
    assert terminated and info["outcome"] == "timeout" and reward < 0


def test_misuse_is_rejected():
    env = LanderEnv()
    with pytest.raises(RuntimeError):
        env.step(COAST)
    env.reset(seed=0)
    for bad in (-1, 6, 1.5):
        with pytest.raises(ValueError):
            env.step(bad)
