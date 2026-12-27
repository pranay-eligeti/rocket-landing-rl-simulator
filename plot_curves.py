"""Plot validation success and reward against training steps (needs matplotlib)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    runs = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((ROOT / "results" / "training").glob("seed*.json"))]
    if not runs:
        raise SystemExit("No results/training/seed*.json files")
    evaluation = json.loads((ROOT / "results" / "evaluation.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, key, label in ((axes[0], "success_rate", "Validation landing success rate"),
                             (axes[1], "mean_reward", "Validation mean episode reward")):
        for run in runs:
            axis.plot([r["timesteps"] / 1e6 for r in run["curve"]],
                      [r[key] for r in run["curve"]], label=f"PPO seed {run['seed']}")
        for name, style in (("heuristic_tuned", "--"), ("heuristic_hand", ":"), ("random", "-.")):
            axis.axhline(evaluation["policies"][name][key], color="black", linestyle=style,
                         linewidth=1, label=f"{name} (eval seeds)")
        axis.set_xlabel("Environment steps (millions)")
        axis.set_title(label)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "learning_curves.png", dpi=130)


if __name__ == "__main__":
    main()
