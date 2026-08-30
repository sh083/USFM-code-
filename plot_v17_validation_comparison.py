from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "v17_validation_comparison_20260804.csv"
OUTPUT_PATH = ROOT / "v17_validation_comparison_20260804.png"


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    labels = ["Original 448", "De-identified 448", "De-identified 512"]
    metrics = [
        ("macro_f1", "Macro F1", "#3B6EA8"),
        ("normal_recall", "Normal recall", "#D89B27"),
        ("simple_recall", "Simple recall", "#CF6A3A"),
        ("complex_recall", "Complex recall", "#6E7F45"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x = range(len(data))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (column, label, color), offset in zip(metrics, offsets):
        values = data[column].to_numpy() * 100
        bars = ax.bar([value + offset for value in x], values, width, label=label,
                      color=color, edgecolor="#2B2B2B", linewidth=0.5)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    ax.set_xticks(list(x), labels)
    ax.set_ylim(65, 100)
    ax.set_ylabel("Patient-level validation metric (%)")
    fig.suptitle("V17 validation comparison", fontsize=16, y=0.98)
    ax.text(
        0.5,
        1.015,
        "Fixed patient split; seed 3407; checkpoint selected by 0.7 x Macro F1 + 0.3 x minimum recall",
        transform=ax.transAxes,
        fontsize=9,
        color="#4A4A4A",
        ha="center",
    )
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
