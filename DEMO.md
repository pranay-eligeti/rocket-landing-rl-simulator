# 30-second demo

Run from the project folder after `pip install -r requirements-ci.txt` (no torch needed: the
committed policy runs in NumPy).

```bash
python viewer.py --port 8700      # open http://127.0.0.1:8700
```

1. (10 s) "This is an educational 2D lander in made-up units. The policy was trained with PPO."
   Press **Run** with policy PPO, seed 1000000, and watch it steer to the pad and touch down.
2. (10 s) Switch to **Random** on the same seed: same start and same wind, it fails.
3. (10 s) Switch to **Heuristic (tuned)**: "A tuned classical controller does this task about as
   well as RL or better, and I report that." Show the results table in the README.

Without a browser:

```bash
python evaluate.py --committed-only --episodes 200 --out runs/quick.json
```
