"""Tabular RL in an abstract rocket-landing game, not vehicle control."""
import argparse
import random
from dataclasses import dataclass

# Unitless game cells and ticks; no real dynamics, actuators, or flight parameters.
SPAN = 5
TICKS = 6
ACTIONS = (0, -1, 1)  # stay, left, right in the toy grid
GAMMA = .95
ALPHA = .15


@dataclass(frozen=True)
class Scenario:
    offset: int
    drift: tuple[int, ...]


def scenarios(count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        yield Scenario(rng.choice((-4, -3, -2, -1, 1, 2, 3, 4)),
                       tuple(rng.choices((-1, 0, 1), weights=(15, 70, 15), k=TICKS)))


def step(state, action, drift):
    """Return new state, reward, terminal flag and successful landing flag."""
    x, ticks = state
    if ticks <= 0 or abs(x) > SPAN or action not in ACTIONS or drift not in ACTIONS:
        raise ValueError("Invalid toy state/action/drift")
    new = x + action + drift, ticks - 1
    if abs(new[0]) > SPAN:
        return new, -1.0, True, False
    if new[1] == 0:
        success = new[0] == 0
        return new, 1.0 if success else -1.0, True, success
    return new, -.03, False, False


def best_action(q, state):
    values = q.get(state, (0.0, 0.0, 0.0))
    return ACTIONS[max(range(len(ACTIONS)), key=values.__getitem__)]


def update(q, state, action, reward, new, done):
    values = q.setdefault(state, [0.0] * len(ACTIONS))
    target = reward if done else reward + GAMMA * max(q.get(new, (0.0,) * len(ACTIONS)))
    index = ACTIONS.index(action)
    values[index] += ALPHA * (target - values[index])


def train(episodes=12_000, seed=13, block=2_000):
    """Q-learning with epsilon-greedy exploration and a decaying epsilon schedule."""
    if episodes < 1 or block < 1:
        raise ValueError("episodes and block must be positive")
    q, history = {}, []
    action_rng = random.Random(seed + 1)
    block_wins, block_count, block_return = 0, 0, 0.0
    for i, scenario in enumerate(scenarios(episodes, seed)):
        epsilon = max(.05, .9 * (1 - i / max(1, episodes - 1)))
        state = (scenario.offset, TICKS)
        total = 0.0
        for drift in scenario.drift:
            action = action_rng.choice(ACTIONS) if action_rng.random() < epsilon else best_action(q, state)
            new, reward, done, success = step(state, action, drift)
            update(q, state, action, reward, new, done)
            total += reward
            state = new
            if done:
                block_wins += success
                break
        block_count += 1
        block_return += total
        if block_count == block or i + 1 == episodes:
            history.append((i + 1, block_count, block_wins / block_count, block_return / block_count))
            block_wins, block_count, block_return = 0, 0, 0.0
    return q, history


def play(scenario, policy):
    state = scenario.offset, TICKS
    total = 0.0
    for drift in scenario.drift:
        state, reward, done, success = step(state, policy(state), drift)
        total += reward
        if done:
            return total, success
    raise AssertionError("Every generated episode must terminate")


def center_heuristic(state):
    x, _ = state
    return -1 if x > 0 else 1 if x < 0 else 0


def evaluate(q, count=1_200, seed=1301):
    """Frozen policy; all policies get identical held-out starts and drift sequences."""
    if count < 1:
        raise ValueError("evaluation count must be positive")
    held_out = list(scenarios(count, seed))
    rng = random.Random(seed + 1)
    policies = {"Random": lambda _: rng.choice(ACTIONS),
                "Center heuristic": center_heuristic,
                "Learned Q-table": lambda state: best_action(q, state)}
    result = {}
    for name, policy in policies.items():
        outcomes = [play(scenario, policy) for scenario in held_out]
        wins = sum(success for _, success in outcomes)
        result[name] = dict(episodes=count, successes=wins, success_rate=wins / count,
                            mean_reward=sum(reward for reward, _ in outcomes) / count)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=12_000)
    p.add_argument("--eval-episodes", type=int, default=1_200)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()
    if args.episodes < 1 or args.eval_episodes < 1:
        p.error("episode counts must be positive")
    eval_seed = args.seed + 1288
    print("SIMULATED unitless grid game; no real rocket data, physics, or controller.")
    print(f"Train episodes: {args.episodes}; seed: {args.seed}; action RNG: {args.seed+1}")
    q, history = train(args.episodes, args.seed)
    print(f"Learned {len(q)} visited nonterminal states; training block results (with exploration):")
    print("Episodes through | block size | success | mean reward | success bar")
    for through, size, rate, reward in history:
        print(f"{through:>16} | {size:>10} | {rate:>6.1%} | {reward:>11.3f} | {'#' * round(24 * rate)}")
    result = evaluate(q, args.eval_episodes, eval_seed)
    print(f"Held-out scenario seed: {eval_seed}; random baseline RNG: {eval_seed+1}; {args.eval_episodes} episodes per policy")
    print("Policy              Landed / total   Success   Mean reward")
    for name, score in result.items():
        print(f"{name:<19} {score['successes']:>5}/{score['episodes']:<5}    {score['success_rate']:>7.1%}   {score['mean_reward']:>11.3f}")
    learned = result["Learned Q-table"]["success_rate"]
    for baseline in ("Random", "Center heuristic"):
        print(f"Learned minus {baseline} success: {100*(learned-result[baseline]['success_rate']):+.1f} percentage points")
    print("Toy benchmark only; results do not transfer to physical flight or safety guarantees.")


if __name__ == "__main__":
    main()
