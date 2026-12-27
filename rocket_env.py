"""Original educational 2D lander game, Gymnasium compatible.

Not a model of any real vehicle: point-mass dynamics in made-up "sim units",
idealised thrusters, no aerodynamics, sensors or actuator lag.
"""
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DT = 0.1                 # seconds per step (sim time)
MAX_STEPS = 300          # 30 s time limit
GRAVITY = 2.0
MAIN_ACCEL = 4.5         # main engine acceleration along the body axis
TURN_ACCEL = 1.5         # angular acceleration from side thrusters (rad/s^2)
FUEL_CAPACITY = 10.0     # seconds of main-engine burn
SIDE_BURN = 0.2          # side thruster fuel use relative to main engine
WIND_MAX = 0.4           # constant horizontal wind acceleration, hidden from the agent
GUST_STD = 0.1           # per-step horizontal gust noise
X_LIMIT, Y_LIMIT = 15.0, 25.0
TIP_LIMIT = math.pi / 2

# Touchdown success thresholds (all must hold at ground contact).
PAD_HALF_WIDTH = 1.5
MAX_VX, MAX_VY = 0.5, 1.0
MAX_TILT, MAX_SPIN = 0.15, 0.3

# Discrete actions as (main engine on, rotation command: -1 left, +1 right).
ACTIONS = ((0, 0), (1, 0), (0, -1), (0, 1), (1, -1), (1, 1))

# Observation = state divided by these scales, then fuel fraction and time left.
OBS_SCALE = (10.0, 10.0, 3.0, 3.0, 0.5, 1.0)

# Reward constants.
LAND_REWARD = 10.0
CRASH_REWARD = -10.0
MAIN_COST = 0.005        # per step with the main engine on
SIDE_COST = 0.0005       # per step with a side thruster on


def potential(x, y, vx, vy, theta, omega):
    """Shaping potential: higher (closer to zero) when near the pad, slow and upright."""
    return -(0.2 * math.hypot(x, y) + 0.2 * math.hypot(vx, vy) + abs(theta) + 0.2 * abs(omega))


def touchdown_ok(x, vx, vy, theta, omega):
    return (abs(x) <= PAD_HALF_WIDTH and abs(vx) <= MAX_VX and abs(vy) <= MAX_VY
            and abs(theta) <= MAX_TILT and abs(omega) <= MAX_SPIN)


class LanderEnv(gym.Env):
    """State: x, y, vx, vy, theta (positive = leaning right), omega, fuel, step count.

    ``reset(seed=s)`` fixes the start state, wind and the whole gust sequence, so every
    policy evaluated with seed ``s`` faces the same scenario whatever it does.
    """

    metadata = {"render_modes": []}

    def __init__(self):
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self.state = None
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        low = (-6.0, 10.0, -1.5, -2.0, -0.25, -0.2)
        high = (6.0, 14.0, 1.5, 0.0, 0.25, 0.2)
        self.state = [float(v) for v in rng.uniform(low, high)]
        self.wind = float(rng.uniform(-WIND_MAX, WIND_MAX))
        self.gusts = rng.normal(0.0, GUST_STD, MAX_STEPS).tolist()
        self.fuel = FUEL_CAPACITY
        self.steps = 0
        self.done = False
        return self._obs(), {"wind": self.wind}

    def _obs(self):
        scaled = [value / scale for value, scale in zip(self.state, OBS_SCALE)]
        scaled += [self.fuel / FUEL_CAPACITY, 1.0 - self.steps / MAX_STEPS]
        return np.array(scaled, dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")
        main, side = ACTIONS[int(action)]
        if self.fuel <= 0.0:
            main, side = 0, 0
        self.fuel = max(0.0, self.fuel - DT * (main + SIDE_BURN * abs(side)))

        x, y, vx, vy, theta, omega = self.state
        before = potential(x, y, vx, vy, theta, omega)
        # Semi-implicit Euler: velocities first, then positions.
        omega += side * TURN_ACCEL * DT
        theta += omega * DT
        vx += (main * MAIN_ACCEL * math.sin(theta) + self.wind + self.gusts[self.steps]) * DT
        vy += (main * MAIN_ACCEL * math.cos(theta) - GRAVITY) * DT
        x += vx * DT
        y += vy * DT
        self.steps += 1

        outcome = None
        if y <= 0.0:
            y = 0.0
            outcome = "landed" if touchdown_ok(x, vx, vy, theta, omega) else "crashed"
        elif abs(x) > X_LIMIT or y > Y_LIMIT or abs(theta) > TIP_LIMIT:
            outcome = "out_of_bounds"
        elif self.steps >= MAX_STEPS:
            outcome = "timeout"
        self.state = [x, y, vx, vy, theta, omega]

        reward = potential(x, y, vx, vy, theta, omega) - before
        reward -= MAIN_COST * main + SIDE_COST * abs(side)
        if outcome is not None:
            reward += LAND_REWARD if outcome == "landed" else CRASH_REWARD
            self.done = True
        # The time limit is a real failure here (time left is observed), so it terminates.
        info = {"outcome": outcome, "is_success": outcome == "landed", "fuel": self.fuel,
                "main": main, "side": side}
        return self._obs(), float(reward), self.done, False, info
