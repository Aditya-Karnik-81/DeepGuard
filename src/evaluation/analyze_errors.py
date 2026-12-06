"""Error analysis for DeepGuard video-level test predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "video_id",
    "true_label",
    "predicted_label",
    "mean_fake_probability",
    "max_fake_probability",
    "min_fake_probability",
    "num_frames",
)

RETAINED_COLUMNS = list(REQUIRED_COLUMNS)


def _plot_error_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Plot mean_fake_probability histograms for correct and incorrect REAL/FAKE groups."""
    groups = [
        ("Correct REAL", df[(df["true_label"] == 0) & (df["predicted_label"] == 0)], "#2ca02c"),
        ("Incorrect REAL (FP)", df[(df["true_label"] == 0) & (df["predicted_label"] == 1)], "#ff7f0e"),
        ("Correct FAKE", df[(df["true_label"] == 1) & (df["predicted_label"] == 1)], "#1f77b4"),
        ("Incorrect FAKE (FN)", df[(df["true_label"] == 1) & (df["predicted_label"] == 0)], "#d62728"),
    ]

    bins = np.linspace(0.0, 1.0, 26)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    axes_flat = axes.ravel()

    for ax, (title, subset, color) in zip(axes_flat, groups):
        probs = subset["mean_fake_probability"].to_numpy()
        if len(probs) > 0:
            ax.hist(probs, bins=bins, color=color, alpha=0.8, edgecolor="black", linewidth=0.5)
        ax.set_title(f"{title} (n={len(subset)})")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylabel("Video Count")
        ax.grid(True, alpha=0.3)

    axes_flat[2].set_xlabel("Mean FAKE Probability")
    axes_flat[3].set_xlabel("Mean FAKE Probability")
    fig.suptitle("Video-Level Mean FAKE Probability Distribution by Outcome", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def analyze_errors(
    input_csv: str | Path = "outputs/video_predictions.csv",
    output_dir: str | Path = "outputs",
) -> None:
    """Analyze false positives and false negatives from saved video_predictions.csv."""
    input_path = Path(input_csv)
    if not input_path.exists():
        raise FileNotFoundError(f"Video predictions CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Video predictions CSV is empty: {input_path}")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input CSV {input_path} is missing required columns: {missing_cols}"
        )

    for num_col in (
        "true_label",
        "predicted_label",
        "mean_fake_probability",
        "max_fake_probability",
        "min_fake_probability",
        "num_frames",
    ):
        df[num_col] = pd.to_numeric(df[num_col], errors="raise")

    invalid_labels = set(df["true_label"].unique()) - {0, 1}
    invalid_preds = set(df["predicted_label"].unique()) - {0, 1}
    if invalid_labels or invalid_preds:
        raise ValueError(
            f"Expected binary labels {{0, 1}}; found true={invalid_labels}, pred={invalid_preds}"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fn_df = (
        df[(df["true_label"] == 1) & (df["predicted_label"] == 0)][RETAINED_COLUMNS]
        .sort_values("mean_fake_probability", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )
    fp_df = (
        df[(df["true_label"] == 0) & (df["predicted_label"] == 1)][RETAINED_COLUMNS]
        .sort_values("mean_fake_probability", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )

    fn_tagged = fn_df.copy()
    fn_tagged["error_type"] = "FALSE_NEGATIVE"
    fn_tagged["wrong_class_confidence"] = 1.0 - fn_tagged["mean_fake_probability"]

    fp_tagged = fp_df.copy()
    fp_tagged["error_type"] = "FALSE_POSITIVE"
    fp_tagged["wrong_class_confidence"] = fp_tagged["mean_fake_probability"]

    most_confident_df = (
        pd.concat([fn_tagged, fp_tagged], ignore_index=True)
        .sort_values("wrong_class_confidence", ascending=False, kind="mergesort")
        .head(20)
        .reset_index(drop=True)
    )

    fn_path = out_dir / "false_negatives.csv"
    fp_path = out_dir / "false_positives.csv"
    top_err_path = out_dir / "most_confident_errors.csv"
    plot_path = out_dir / "error_probability_distribution.png"

    fn_df.to_csv(fn_path, index=False)
    fp_df.to_csv(fp_path, index=False)
    most_confident_df.to_csv(top_err_path, index=False)
    _plot_error_distributions(df, plot_path)

    total_real = int((df["true_label"] == 0).sum())
    total_fake = int((df["true_label"] == 1).sum())
    total_errors = len(fn_df) + len(fp_df)

    print(f"\n=== DeepGuard Video-Level Error Analysis ({len(df)} videos) ===")
    print(f"Input CSV:              {input_path}")
    print(f"Total errors:           {total_errors} ({(total_errors / len(df)) * 100:.2f}%)")
    print(f"False Positives (REAL): {len(fp_df)} / {total_real} "
          f"({(len(fp_df) / max(1, total_real)) * 100:.2f}% of REAL)")
    print(f"False Negatives (FAKE): {len(fn_df)} / {total_fake} "
          f"({(len(fn_df) / max(1, total_fake)) * 100:.2f}% of FAKE)")

    if not fp_df.empty:
        print(
            f"\nFalse Positives stats:  avg mean_fake_prob={fp_df['mean_fake_probability'].mean():.4f}, "
            f"avg num_frames={fp_df['num_frames'].mean():.2f}"
        )
    else:
        print("\nFalse Positives stats:  none")

    if not fn_df.empty:
        print(
            f"False Negatives stats:  avg mean_fake_prob={fn_df['mean_fake_probability'].mean():.4f}, "
            f"avg num_frames={fn_df['num_frames'].mean():.2f}"
        )
    else:
        print("False Negatives stats:  none")

    if not most_confident_df.empty:
        print("\nTop 20 Most Confidently Incorrect Videos:")
        print(
            most_confident_df[
                ["video_id", "error_type", "mean_fake_probability", "num_frames"]
            ].to_string(index=False)
        )

    print(f"\nSaved false negatives to:       {fn_path}")
    print(f"Saved false positives to:       {fp_path}")
    print(f"Saved most confident errors to: {top_err_path}")
    print(f"Saved distribution plot to:     {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze errors in DeepGuard video-level test predictions."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="outputs/video_predictions.csv",
        help="Path to video_predictions.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to write error analysis CSVs and plot.",
    )
    args = parser.parse_args()
    analyze_errors(input_csv=args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
