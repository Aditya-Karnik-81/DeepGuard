"""Frame-level error analysis for videos misclassified by DeepGuard."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import load_config
from src.models.deepguard_model import DeepGuardModel, get_device
from src.training.train import DeepGuardFaceDataset, build_transforms


def _plot_frame_probabilities(
    frame_df: pd.DataFrame,
    video_summary_df: pd.DataFrame,
    threshold: float,
    output_path: Path,
    max_videos_per_group: int = 12,
) -> None:
    """Plot frame-level fake probabilities across sampled FP and FN videos."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    groups = [
        ("False Positives (Actual REAL)", "FALSE_POSITIVE", "#ff7f0e", False),
        ("False Negatives (Actual FAKE)", "FALSE_NEGATIVE", "#d62728", True),
    ]

    for ax, (title, err_type, color, asc) in zip(axes, groups):
        sub_vid = (
            video_summary_df[video_summary_df["error_type"] == err_type]
            .sort_values("mean_fake_probability", ascending=asc, kind="mergesort")
            .head(max_videos_per_group)
        )
        if sub_vid.empty:
            ax.set_title(f"{title} (n=0)")
            ax.axhline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold:.2f})")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.3)
            continue

        vid_ids = sub_vid["video_id"].tolist()
        for x_idx, vid in enumerate(vid_ids):
            probs = frame_df.loc[frame_df["video_id"] == vid, "fake_probability"].to_numpy()
            jitter = np.linspace(-0.15, 0.15, num=len(probs)) if len(probs) > 1 else np.array([0.0])
            ax.scatter(
                np.full(len(probs), x_idx, dtype=float) + jitter,
                probs,
                color=color,
                alpha=0.65,
                s=22,
            )
            ax.hlines(
                float(np.mean(probs)),
                x_idx - 0.25,
                x_idx + 0.25,
                colors="black",
                linewidth=1.6,
            )

        ax.axhline(
            threshold,
            color="navy",
            linestyle="--",
            linewidth=1.4,
            label=f"Threshold ({threshold:.2f})",
        )
        ax.set_title(f"{title} (sampled {len(vid_ids)} videos)")
        ax.set_xticks(range(len(vid_ids)))
        ax.set_xticklabels(vid_ids, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[0].set_ylabel("Frame FAKE Probability")
    fig.suptitle("Frame-Level FAKE Probabilities Across Misclassified Videos", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def analyze_frame_errors(
    config: dict[str, Any],
    checkpoint_path: Optional[str | Path] = None,
    false_positives_csv: str | Path = "outputs/false_positives.csv",
    false_negatives_csv: str | Path = "outputs/false_negatives.csv",
    threshold: float = 0.45,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run frame-level inference on misclassified test videos and summarize by video_id."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must be in [0.0, 1.0], got {threshold}")

    paths_cfg = config["paths"]
    train_cfg = config["training"]
    target_size = int(config["preprocessing"].get("target_size", 224))

    ckpt_path = Path(checkpoint_path or Path(paths_cfg["checkpoints_dir"]) / "best_model.pt")
    fp_path = Path(false_positives_csv)
    fn_path = Path(false_negatives_csv)
    test_csv_path = Path(paths_cfg["splits_dir"]) / "test.csv"
    outputs_dir = Path(paths_cfg["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    for p in (ckpt_path, fp_path, fn_path, test_csv_path):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    fp_df = pd.read_csv(fp_path)
    fn_df = pd.read_csv(fn_path)

    for name, err_df in (("false_positives.csv", fp_df), ("false_negatives.csv", fn_df)):
        if "video_id" not in err_df.columns:
            raise ValueError(f"{name} missing required column 'video_id'.")

    fp_ids = set(fp_df["video_id"].astype(str))
    fn_ids = set(fn_df["video_id"].astype(str))
    overlap = fp_ids & fn_ids
    if overlap:
        raise ValueError(
            f"Found {len(overlap)} video_id(s) in both FP and FN files: {sorted(overlap)[:5]}"
        )

    error_video_ids = fp_ids | fn_ids
    if not error_video_ids:
        raise ValueError("Both false_positives.csv and false_negatives.csv are empty.")

    error_type_map = {vid: "FALSE_POSITIVE" for vid in fp_ids}
    error_type_map.update({vid: "FALSE_NEGATIVE" for vid in fn_ids})

    dataset = DeepGuardFaceDataset(
        test_csv_path,
        transform=build_transforms(target_size=target_size, is_train=False),
    )
    required_cols = {"video_id", "label", "processed_image_path"}
    missing_cols = required_cols - set(dataset.df.columns)
    if missing_cols:
        raise ValueError(f"Test manifest {test_csv_path} missing required columns: {missing_cols}")

    dataset.df = dataset.df[dataset.df["video_id"].astype(str).isin(error_video_ids)].reset_index(
        drop=True
    )
    if dataset.df.empty:
        raise ValueError(
            "No matching face crops found in test.csv for the provided error video_ids."
        )

    device = get_device(prefer_cuda=True)
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
    )

    model, _ = DeepGuardModel.from_checkpoint(str(ckpt_path), device=device)
    model.eval()

    fake_probs: list[float] = []
    with torch.inference_mode():
        for images, _ in tqdm(loader, desc="Frame inference on error videos"):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            fake_probs.extend(probs.cpu().tolist())

    if len(fake_probs) != len(dataset.df):
        raise RuntimeError(
            f"Prediction count ({len(fake_probs)}) does not match filtered test rows ({len(dataset.df)})."
        )

    sub_df = dataset.df
    frame_df = pd.DataFrame(
        {
            "video_id": sub_df["video_id"].astype(str),
            "sample_id": (
                sub_df["sample_id"].astype(str)
                if "sample_id" in sub_df.columns
                else [f"sample_{i}" for i in range(len(sub_df))]
            ),
            "frame_number": (
                sub_df["frame_number"] if "frame_number" in sub_df.columns else np.nan
            ),
            "timestamp_sec": (
                sub_df["timestamp_sec"] if "timestamp_sec" in sub_df.columns else np.nan
            ),
            "true_label": sub_df["label"].astype(int),
            "error_type": sub_df["video_id"].astype(str).map(error_type_map),
            "fake_probability": fake_probs,
        }
    )
    frame_df["frame_prediction"] = (frame_df["fake_probability"] >= threshold).astype(int)
    frame_df["frame_correct"] = frame_df["frame_prediction"] == frame_df["true_label"]

    video_summary_df = (
        frame_df.groupby("video_id", as_index=False, sort=True)
        .agg(
            error_type=("error_type", "first"),
            true_label=("true_label", "first"),
            mean_fake_probability=("fake_probability", "mean"),
            min_fake_probability=("fake_probability", "min"),
            max_fake_probability=("fake_probability", "max"),
            std_fake_probability=("fake_probability", lambda s: float(np.std(s, ddof=0))),
            pct_frames_fake=("frame_prediction", lambda s: float(np.mean(s == 1) * 100.0)),
            pct_frames_correct=("frame_correct", lambda s: float(np.mean(s) * 100.0)),
            total_frames=("fake_probability", "count"),
        )
    )

    frame_out = outputs_dir / "frame_error_predictions.csv"
    summary_out = outputs_dir / "frame_error_video_summary.csv"
    plot_out = outputs_dir / "frame_error_probability_plot.png"

    frame_df.to_csv(frame_out, index=False)
    video_summary_df.to_csv(summary_out, index=False)
    _plot_frame_probabilities(frame_df, video_summary_df, threshold=threshold, output_path=plot_out)

    print(
        f"\n=== DeepGuard Frame-Level Error Analysis (threshold={threshold:.2f}) ===\n"
        f"Error videos analyzed: {len(video_summary_df)} | Total frames: {len(frame_df)}"
    )
    for err_type in ("FALSE_POSITIVE", "FALSE_NEGATIVE"):
        grp = video_summary_df[video_summary_df["error_type"] == err_type]
        if grp.empty:
            print(f"\n{err_type}: 0 videos")
            continue
        print(
            f"\n{err_type} ({len(grp)} videos):\n"
            f"  Avg mean_fake_prob:  {grp['mean_fake_probability'].mean():.4f}\n"
            f"  Avg min/max prob:    {grp['min_fake_probability'].mean():.4f} / "
            f"{grp['max_fake_probability'].mean():.4f}\n"
            f"  Avg std_fake_prob:   {grp['std_fake_probability'].mean():.4f}\n"
            f"  Avg % frames FAKE:   {grp['pct_frames_fake'].mean():.2f}%\n"
            f"  Avg % frames right:  {grp['pct_frames_correct'].mean():.2f}%\n"
            f"  Avg total frames:    {grp['total_frames'].mean():.2f}"
        )

    print(f"\nSaved frame predictions to: {frame_out}")
    print(f"Saved video summary to:     {summary_out}")
    print(f"Saved probability plot to:  {plot_out}")
    return frame_df, video_summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze frame-level predictions for misclassified DeepGuard test videos."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--false-positives", type=str, default="outputs/false_positives.csv")
    parser.add_argument("--false-negatives", type=str, default="outputs/false_negatives.csv")
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()

    config = load_config(args.config)
    analyze_frame_errors(
        config=config,
        checkpoint_path=args.checkpoint,
        false_positives_csv=args.false_positives,
        false_negatives_csv=args.false_negatives,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
