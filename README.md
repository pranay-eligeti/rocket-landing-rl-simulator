# 2D rocket-landing RL: PPO against a tuned classical controller

An original **educational simulation**. A point-mass lander in made-up "sim units" must touch down
softly and upright on a pad despite hidden wind. It does not model, and is not meant to control,
any real vehicle.

**Question:** can PPO learn this task, and is it actually better than a hand-written feedback
controller given the same observations?

**Answer:** PPO learns it (99.9% landing success across 3 training seeds), but it does
**not** meaningfully beat a tuned classical controller (99.8%). It does clearly beat an untuned
one (73.8%) and random actions (0.0%).

![PPO (left) and tuned heuristic (right) on the first six evaluation seeds](results/demo.gif)

## Architecture

```mermaid
flowchart LR
    E[rocket_env.py<br/>Gymnasium LanderEnv] --> T[train_ppo.py<br/>SB3 PPO, 8 envs]
    V[Validation seeds 500000+] --> T
    T --> C[runs/*.npz checkpoints]
    U[Tuning seeds 200000+] --> H[tune_heuristic.py<br/>cross-entropy search]
    H --> G[heuristic_gains.json]
    C --> EV[evaluate.py]
    G --> EV
    S[Evaluation seeds 1000000+] --> EV
    EV --> R[results/evaluation.json]
    EV --> M[models/ppo_policy.npz<br/>NumPy inference]
    M --> W[viewer.py and make_gif.py]
```

## The environment

| Item | Definition |
|---|---|
| State | `x, y, vx, vy, theta, omega, fuel, step` (pad centre at `x=0`, ground at `y=0`) |
| Observation (8) | `x/10, y/10, vx/3, vy/3, theta/0.5, omega, fuel fraction, time left fraction`; wind is **not** observed |
| Actions (6) | nothing, main engine, turn left, turn right, main + left, main + right |
| Physics | semi-implicit Euler, `dt=0.1`; gravity 2.0; main engine 4.5 along the body axis; turning 1.5 rad/s² |
| Disturbance | constant wind acceleration in ±0.4 per episode plus Gaussian gusts (std 0.1) |
| Start | `x` in ±6, `y` in 10-14, `vx` in ±1.5, `vy` in -2-0, `theta` in ±0.25, `omega` in ±0.2 |
| Fuel | 10 s of main engine; side thrusters use 0.2 of that rate; empty tank disables both |
| **Success** | at ground contact: `abs(x)≤1.5`, `abs(vx)≤0.5`, `abs(vy)≤1.0`, `abs(theta)≤0.15`, `abs(omega)≤0.3` |
| Termination | ground contact; `abs(x)>15`, `y>25` or `abs(theta)>π/2`; 300 steps (counted as failure) |
| Reward | change in `-(0.2·distance + 0.2·speed + abs(theta) + 0.2·abs(omega))`, minus 0.005 (main) and 0.0005 (side) per step, plus **+10** for a landing or **-10** for any other ending |

`reset(seed=s)` fixes the start state, wind and every gust, so all policies face identical
scenarios for a given seed.

## Setup and run

Python 3.11. Run commands from the project folder.

```bash
pip install -r requirements-ci.txt      # enough for the viewer, evaluation of the committed policy, tests
python viewer.py --port 8700            # http://127.0.0.1:8700
python -m pytest -q
```

To retrain (needs torch and stable-baselines3; CPU only):

```bash
pip install -r requirements.txt
python tune_heuristic.py
python train_ppo.py --seed 0 --timesteps 1500000    # repeat for --seed 1 and 2
python evaluate.py --episodes 2000
python plot_curves.py
python make_gif.py
python grid_study.py
```

## Measured results

2000 evaluation seeds (1000000-1001999), never used for training, tuning or checkpoint selection.
Success intervals are Wilson 95%; reward intervals are bootstrap 95%. Raw output:
[`results/evaluation.json`](results/evaluation.json). Command: `python evaluate.py --episodes 2000`.

| Policy | Landed / 2000 | Success (95% CI) | Mean reward (95% CI) |
|---|---:|---:|---:|
| Random actions | 0 | 0.0% (0.0%-0.2%) | -12.19 (-12.24 to -12.14) |
| Heuristic, hand-set gains | 1475 | 73.8% (71.8%-75.6%) | 6.82 (6.41 to 7.22) |
| Heuristic, tuned gains | 1995 | 99.8% (99.4%-99.9%) | 12.45 (12.40 to 12.49) |
| PPO, training seed 0 | 2000 | 100.0% (99.8%-100.0%) | 12.49 (12.48 to 12.50) |
| PPO, training seed 1 | 1994 | 99.7% (99.3%-99.9%) | 12.40 (12.34 to 12.44) |
| PPO, training seed 2 | 1999 | 100.0% (99.7%-100.0%) | 12.48 (12.46 to 12.50) |

Across training seeds (Student-t 95%, only 3 seeds, so wide): mean success 99.9% (99.5% to 100.3%, range 99.7%-100.0%); mean reward 12.46 (12.33 to 12.58). A t-interval can run past 100%.

Paired success-rate difference against the tuned heuristic on identical seeds (bootstrap 95%):

- PPO seed 0: +0.25 points (+0.05 to +0.50)
- PPO seed 1: -0.05 points (-0.40 to +0.25)
- PPO seed 2: +0.20 points (+0.00 to +0.45)

**How to read this.** The tuned heuristic already lands 1995 of 2000, so there is almost no room
to improve on success rate. Differences between PPO seeds and the controller are a few episodes in
2000; any that look "significant" are tiny in size. For this task, the classical controller is the
better engineering choice: 13 interpretable numbers, tuned in about 6 minutes on a shared CPU.

The committed `models/ppo_policy.npz` (about 20 KB, trained here) is the actor of training seed
2, chosen by validation score, not by evaluation score.

![Learning curves](results/learning_curves.png)

Curves show 200 validation episodes every 100k steps (data in `results/training/`). PPO used
8 environments, two 64-unit tanh layers, learning rate 1e-3 decaying linearly, `n_steps=512`,
batch 256, 10 epochs, `gamma=0.995`, GAE 0.95, entropy 0.01. Wall time per seed was
26 to 29 minutes on a laptop that was busy with other jobs, so it says little about PPO's speed.

## The earlier toy grid (kept, rules unchanged)

The first version of this project is a 6-tick discrete grid game (`demo.py`), where tabular
Q-learning scored 69.6% against 70.1% for a "move to centre" rule and 10.9% for random.
`python grid_study.py` explains that result
([`results/grid_study.json`](results/grid_study.json), same 1200 held-out scenarios):

| Policy on the toy grid | Success |
|---|---:|
| Exact optimum (dynamic programming) | 70.1% |
| Centre heuristic | 70.1% |
| Q-learning, visit-count step size, 200k episodes, 5 seeds | 70.1% (all five) |
| Original Q-learning, 12k episodes, 5 seeds | 65.6% mean (63.1-69.6%) |

The heuristic was already optimal, so nothing could beat it. The reported 69.6% was also the best
of five training seeds, not typical. Those grid numbers are **not comparable** with the 2D lander:
it is a different environment with its own baselines.

## Design trade-offs

- **Own environment instead of Gymnasium's LunarLander:** every rule fits in one readable file and
  needs no Box2D, at the cost of far simpler physics and no external benchmark to compare with.
- **Discrete actions:** simpler to learn and to hand-control than continuous throttle and gimbal.
- **Shaped reward:** makes learning fast, but it encodes designer knowledge about what "good" is.
- **Tuned baseline:** comparing only against the hand-set controller (73.8%) would have made PPO
  look far better than it is.
- **NumPy inference:** the demo and CI need no torch; a test checks that it picks the same actions
  as stable-baselines3 (skipped where torch is absent).

## Limitations

- Toy physics: no aerodynamics, mass change, actuator lag, sensor noise or continuous throttle.
  Nothing here transfers to real hardware.
- The task turned out to be easy for a well-tuned controller, so it cannot separate strong methods.
- Three training seeds; one fixed hyperparameter setting, no search.
- No robustness test outside the training distribution (stronger wind, different gravity or starts).
- Success is measured with deterministic (greedy) actions.
- Seeded results can differ slightly across platforms because of floating-point maths.

Cost: no paid services or external APIs; CPU only.
