# 13 · Simulated rocket landing: tabular RL

**Interview pitch:** Train a Q-table from scratch in a deliberately abstract, unitless landing game; compare its frozen policy with random and a simple heuristic on identical held-out scenarios. **This does not model rocket physics, provide vehicle-control instructions, or use real flight data.** It is an RL benchmark in a toy grid.

## Architecture

```mermaid
flowchart LR
    A[Seeded training scenarios] --> B[Discrete game environment]
    B --> C[Reward and terminal outcome]
    C --> D[Tabular Q-learning update]
    D --> E[Epsilon-greedy exploration]
    E --> B
    D --> F[Frozen learned policy]
    G[Separate seeded holdout scenarios] --> H[Shared scenario evaluation]
    F --> H
    I[Random and center heuristic] --> H
    H --> J[Success and mean return table]
```

## Setup and run

Python 3.11+; verified on **3.14.6**. Standard library only. From this directory:

```powershell
python -B demo.py
python -B -m unittest discover -v
# Optional shorter experiment, not the reported default benchmark:
python -B demo.py --episodes 2000 --eval-episodes 400 --seed 13
```

No dataset, trained weights, credentials, dependencies, internet, simulator installation, or hardware required; each run trains a new Q-table in memory. All mechanics are fictional, discrete game rules without physical units. An episode lasts at most six ticks and succeeds when the toy marker finishes centered inside the grid. Stochastic drift, an out-of-grid terminal state, and terminal reward make it a sequential decision process rather than a classifier.

## Method and actual test evidence

- State: discrete column and remaining ticks. Actions are three toy-grid moves; drift is generated independently of the policy. Reward = +1 for a successful terminal state, −1 for a miss/out-of-grid terminal state, −0.03 per nonterminal tick. Evaluate undiscounted episode reward; train with discounted Q-learning. Tabular updates use next-state values only for nonterminal transitions.
- Train 12,000 seeded episodes (scenario seed 13, exploration seed 14), with epsilon linearly decaying to a floor. Training block success measures exploratory behavior, not independent evaluation.
- Freeze the Q-table and compare against two baselines, random and a deterministic center heuristic, on 1,200 common held-out scenarios per policy (seed 1301; random-policy RNG seed 1302). No weight updates on holdout and no cherry-picking successful scenarios.

Actual default run (Python 3.14.6): 63 nonterminal state entries visited. Exploratory training success rose from 15.9% in episodes 1–2,000 to 63.8% in the final 2,000. Held-out metrics computed by executing every episode:

| Policy | Successful / 1,200 | Success | Mean episode reward |
|---|---:|---:|---:|
| Random | 131 | 10.9% | −0.918 |
| Center heuristic | 841 | 70.1% | 0.252 |
| Learned Q-table | 835 | 69.6% | 0.242 |

Learned success was **+58.7 percentage points vs random, −0.5 points vs the heuristic**. The heuristic narrowly wins here, so the honest result is that RL learned useful behavior but did not improve on the simple rule. No claim of statistical significance, optimality, or physical landing performance.

**7/7 unittest tests passed** and default demo exited 0. Tests cover episode transitions and terminal rewards, discounted/nonterminal vs terminal Q updates, independent/repeatable seeds, actual table updates and training blocks, frozen repeatable evaluation, and the learned-vs-random comparison in a small fixed-seed run. See `evidence.txt` for the full transcript including training bars, held-out counts and exact exit codes.

## Limitations, cost, tradeoffs

- Fictional grid transitions omit continuous motion, orientation, vertical dynamics, engines, fuel, sensor uncertainty, constraints and all actual flight mechanics. No real-world control, hardware integration, or safe-operation claims. Never transfer this policy or its game parameters to a physical system.
- One train/eval seed pair, same game distribution, no confidence interval or robustness study; training blocks also reflect declining exploration. More seeds and altered game scenarios are useful evaluation extensions. The simple heuristic is a strong, cheap comparator; using RL solely because it is fashionable would be unjustified here.
- $0 model/compute-service charges, CPU only; O(episodes × ticks) training, O(visited states × actions) Q memory, bounded small horizon. Tabular learning is inspectable and fast on this game. Deep RL, an external physics engine, hosted compute, or hardware would add complexity without answering the toy benchmark question. Terminal bars avoid dashboard dependencies.

## 30-second demo

1. Run `python -B demo.py`; identify the toy simulator and fixed seeds.
2. Show the computed training block progression and held-out success/reward table. Point out that Q-learning beats random but not the heuristic; this is a meaningful negative result, not a failure to run.
3. Run `python -B -m unittest discover -v`. Explain the terminal-target and frozen-evaluation tests and the lack of transfer to real flight.
