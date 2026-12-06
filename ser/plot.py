"""Render confusion matrices or training curves with matplotlib."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cache import LABELS


def plot_results(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, panels = plt.subplots(1, 2, figsize=(10.8, 4.9), layout="constrained")
    for ax, name, title in zip(panels, ("scratch", "resnet18"), ("Scratch CNN", "Frozen ResNet18")):
        info = data["models"][name]
        counts = np.asarray(info["confusion_true_by_predicted"])
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="equal")
        for (row, col), v in np.ndenumerate(rates):
            ax.text(col, row, f"{100*v:.0f}%", ha="center", va="center", color="white" if v>.52 else "#17324d")
        ax.set_xticks(range(5), LABELS, rotation=25, ha="right")
        ax.set_yticks(range(5), [f"{lab} ({total})" for lab,total in zip(LABELS,counts.sum(1))])
        ax.set_xlabel("Predicted emotion")
        ax.set_ylabel("True emotion (support)")
        ax.set_title(f"{title}   ·   UAR {info['uar']:.1%}")
    purpose = {r["purpose"] for r in data["models"].values()}
    prefix = "Local preview" if "local_cpu_preview" in purpose else "Model evaluation"
    fig.suptitle(f"{prefix}   |   {data['split']} split, {info['samples']:,} clips", fontsize=15)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_training_curves(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    configs = report["configs"]
    cols = min(4, len(configs))
    fig, panels = plt.subplots((len(configs) + cols - 1) // cols, cols, squeeze=False,
                               figsize=(3.6 * cols, 3.2 * ((len(configs) + cols - 1) // cols)),
                               sharex=True, sharey=True, layout="constrained")
    colors = ("#087D87", "#9E3A25")
    for ax, (config, info) in zip(panels.flat, configs.items()):
        for index, run in enumerate(info["per_seed"].values()):
            history = run["history"]
            epochs = [row["epoch"] for row in history]
            for key, color, label in zip(("train_probe_uar", "uar"), colors, ("Train probe", "Validation")):
                ax.plot(epochs, [row[key] for row in history], color=color, alpha=0.65,
                        lw=1.3, label=label if index == 0 else None)
        ax.axhline(0.20, color="#697681", lw=0.8, linestyle="--")
        ax.grid(axis="y", alpha=0.18)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f"{config} · {info['arch']} · {info['pool']}")
    for ax in list(panels.flat)[len(configs):]:
        ax.set_visible(False)
    panels.flat[0].legend(loc="best", frameon=False, fontsize=9)
    fig.suptitle("Training and validation UAR by configuration")
    fig.supxlabel("Epoch")
    fig.supylabel("UAR")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--training-curves", action="store_true")
    args = parser.parse_args()
    plot = plot_training_curves if args.training_curves else plot_results
    plot(json.loads(args.metrics.read_text(encoding="utf-8")), args.out)
