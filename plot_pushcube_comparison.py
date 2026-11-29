"""Plot the training probes and the held-out comparison."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_run", type=Path)
    parser.add_argument("entropy_run", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--peak-metrics", type=Path)
    args = parser.parse_args()
    reports = [("Final", json.loads(args.metrics.read_text()))]
    if args.peak_metrics:
        reports.append(("Best monitor", json.loads(args.peak_metrics.read_text())))
    groups = [
        ("baseline", args.baseline_run, "Baseline (0)", "#1f5a83", "o"),
        ("entropy", args.entropy_run, "Entropy (0.01)", "#a44723", "s"),
    ]

    fig, (curve, final) = plt.subplots(
        1, 2, figsize=(9.5, 3.7), gridspec_kw={"width_ratios": (1.8, 1)},
        layout="constrained",
    )
    fig.suptitle("PushCube-v1 | PPO entropy comparison", fontsize=15, fontweight="bold")
    for position, (key, path, label, color, marker) in enumerate(groups):
        events = EventAccumulator(str(path)).Reload()
        points = events.Scalars("eval/success_once")
        assert events.Scalars("losses/policy_loss")[-1].step == 1_048_576
        curve.plot(
            [point.step / 1_000_000 for point in points],
            [point.value for point in points],
            color=color, marker=marker, markersize=4, label=label,
        )
        for checkpoint_index, (_, report) in enumerate(reports):
            count = report[key]["n_successful"]
            total = report[key]["n_episodes"]
            success_rate = count / total
            offset = (position - 0.5) * 0.33
            final.bar(
                checkpoint_index + offset, success_rate, color=color, width=0.28,
                label=label if checkpoint_index == 0 else None,
            )
            final.text(
                checkpoint_index + offset, success_rate + 0.035,
                f"{count}/{total}", ha="center", fontsize=10,
            )

    curve.set_title("During training · 16 fixed episodes", loc="left", fontsize=11)
    curve.set_xlabel("Environment steps (millions)")
    curve.set_ylabel("Success rate")
    curve.legend(frameon=False, loc="upper right")
    final.set_title("Held-out evaluation · 50 episodes", loc="left", fontsize=11)
    final.set_xticks(range(len(reports)), [name for name, _ in reports])
    for axis in (curve, final):
        axis.set_ylim(0, 1.15)
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", color="#dce2e9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
