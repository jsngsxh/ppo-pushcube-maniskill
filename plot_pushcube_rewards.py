"""Summarize the paired reward experiments and plot learning speed and reliability."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


SEEDS = (1, 2, 3)
GROUPS = (("original", "baseline", "Original reward", "#245875"),
          ("progress", "entropy", "Progress reward", "#936023"))


def read_curves(runs, reward):
    curves = []
    for seed in SEEDS:
        events = EventAccumulator(str(runs / f"reward-{reward}-seed{seed}")).Reload()
        losses = events.Scalars("losses/policy_loss")
        assert losses[-1].step == 262_144 and all(np.isfinite(point.value) for point in losses)
        series = events.Scalars("eval/success_once")
        steps = [point.step for point in series]
        assert steps == list(range(0, 262_144, 32_768))
        curves.append([point.value for point in series])
    return steps, np.asarray(curves)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    evaluations = [
        json.loads((args.runs / f"reward-comparison-seed{seed}" / "evaluation.json").read_text())
        for seed in SEEDS
    ]
    fig, (curves_axis, final_axis) = plt.subplots(
        1, 2, figsize=(9.7, 3.7), layout="constrained",
        gridspec_kw={"width_ratios": [1.45, 1]},
    )
    fig.suptitle("PushCube-v1 | PPO reward ablation", fontsize=15, fontweight="bold")
    results = {}
    for index, (reward, key, label, color) in enumerate(GROUPS):
        steps, curves = read_curves(args.runs, reward)
        steps = np.asarray(steps) / 1_000
        curves_axis.plot(steps, curves.mean(axis=0), "o-", color=color, markersize=4, label=label)
        curves_axis.fill_between(steps, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.16)
        rows = []
        for seed, report in zip(SEEDS, evaluations):
            run = report[key]
            episodes = run["episodes"]
            assert len(episodes) == run["n_episodes"] == 50
            assert run["batch_seed"] == 30_001
            rows.append({
                "seed": seed,
                "success_once": run["n_successful"],
                "success_at_end": sum(episode["success_at_end"] for episode in episodes),
                "outcomes": dict(Counter(episode["outcome"] for episode in episodes)),
            })
        success_rates = [row["success_once"] / 50 for row in rows]
        offset = (index - 0.5) * 0.34
        positions = np.arange(len(SEEDS)) + offset
        final_axis.bar(positions, success_rates, width=0.29, color=color)
        for x, row in zip(positions, rows):
            final_axis.text(x, row["success_once"] / 50 + 0.035, str(row["success_once"]), ha="center", fontsize=9)
        results[reward] = {
            "runs": rows,
            "mean_success_rate": float(np.mean(success_rates)),
            "mean_success_at_end_rate": sum(row["success_at_end"] for row in rows) / 150,
            "mean_monitor_success_rate": float(curves.mean()),
        }

    curves_axis.set_title("During training · mean and range across 3 seeds", loc="left", fontsize=10)
    curves_axis.set_xlabel("Environment steps (thousands)")
    curves_axis.set_ylabel("Success rate")
    curves_axis.legend(frameon=False, loc="upper left", fontsize=9)
    final_axis.set_title("Final checkpoints · 50 held-out episodes each", loc="left", fontsize=10)
    final_axis.set_xticks(range(len(SEEDS)), ["Seed 1", "Seed 2", "Seed 3"])
    for axis in (curves_axis, final_axis):
        axis.set_ylim(0, 1.15)
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", color="#dce2e9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    fig.savefig(args.output / "reward-comparison.png", dpi=180, facecolor="white")
    (args.output / "reward-summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
