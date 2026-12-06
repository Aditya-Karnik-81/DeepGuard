"""Validation-set threshold sweep for DeepGuard video-level classification."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import load_config
from src.models.deepguard_model import DeepGuardModel, get_device
from src.training.train import DeepGuardFaceDataset, build_transforms


def _plot_threshold_curves(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot precision, recall, and F1-score against classification threshold."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results_df["threshold"], results_df["precision"], marker="o", label="Precision (FAKE)")
    ax.plot(results_df["threshold"], results_df["recall"], marker="s", label="Recall (FAKE)")
    ax.plot(results_df["threshold"], results_df["f1_score"], marker="^", linestyle="--", label="F1-score")
    ax.axhline(0.80, color="gray", linestyle=":", linewidth=1.2, label="80% Recall Target")
    ax.set_xlabel("Classification Threshold (Mean FAKE Probability)")
    ax.set_ylabel("Score")
    ax.set_title("Validation Video-Level Precision, Recall & F1 vs Threshold")
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def analyze_thresholds(
    config: dict[str, Any],
    checkpoint_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Run a threshold sweep on datasets/splits/val.csv aggregated by video_id."""
    paths_cfg = config["paths"]
    train_cfg = config["training"]
    target_size = int(config["preprocessing"].get("target_size", 224))

    ckpt_path = Path(checkpoint_path or Path(paths_cfg["checkpoints_dir"]) / "best_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    splits_dir = Path(paths_cfg["splits_dir"])
    val_csv_path = splits_dir / "val.csv"
    if not val_csv_path.exists():
        raise FileNotFoundError(f"Validation split manifest not found: {val_csv_path}")

    outputs_dir = Path(paths_cfg["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    val_dataset = DeepGuardFaceDataset(
        val_csv_path,
        transform=build_transforms(target_size=target_size, is_train=False),
    )

    required_cols = {"video_id", "label"}
    missing_cols = required_cols - set(val_dataset.df.columns)
    if missing_cols:
        raise ValueError(f"Validation manifest missing required columns: {missing_cols}")

    device = get_device(prefer_cuda=True)
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
    )

    model, _ = DeepGuardModel.from_checkpoint(str(ckpt_path), device=device)
    model.eval()

    frame_fake_probs: list[float] = []
    with torch.inference_mode():
        for images, _ in tqdm(val_loader, desc="Validation inference for threshold sweep"):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            frame_fake_probs.extend(probs.cpu().tolist())

    if len(frame_fake_probs) != len(val_dataset.df):
        raise RuntimeError(
            f"Prediction count ({len(frame_fake_probs)}) does not match "
            f"validation manifest row count ({len(val_dataset.df)})."
        )

    frame_df = pd.DataFrame(
        {
            "video_id": val_dataset.df["video_id"].astype(str),
            "true_label": val_dataset.df["label"].astype(int),
            "fake_prob": frame_fake_probs,
        }
    )

    label_nunique = frame_df.groupby("video_id")["true_label"].nunique()
    conflicting = label_nunique[label_nunique > 1]
    if not conflicting.empty:
        raise ValueError(
            f"Conflicting ground-truth labels found for {len(conflicting)} video_id(s): "
            f"{list(conflicting.index[:5])}"
        )

    video_df = frame_df.groupby("video_id", as_index=False, sort=True).agg(
        true_label=("true_label", "first"),
        num_frames=("fake_prob", "count"),
        mean_fake_probability=("fake_prob", "mean"),
    )
    if video_df.empty:
        raise ValueError("No videos found after grouping validation predictions.")

    y_true = video_df["true_label"].to_numpy()
    y_prob = video_df["mean_fake_probability"].to_numpy()

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    rows: list[dict[str, Any]] = []

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fp = int(cm[0, 1])
        fn = int(cm[1, 0])
        rows.append(
            {
                "threshold": thresh,
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
                "false_positives": fp,
                "false_negatives": fn,
            }
        )

    results_df = pd.DataFrame(rows)
    csv_path = outputs_dir / "threshold_analysis.csv"
    plot_path = outputs_dir / "threshold_analysis.png"
    results_df.to_csv(csv_path, index=False)
    _plot_threshold_curves(results_df, plot_path)

    print(
        f"\n=== DeepGuard Validation Threshold Analysis ({len(video_df)} videos, "
        f"{len(frame_df)} frames) ==="
    )
    print(f"Checkpoint: {ckpt_path}\n")
    header = (
        f"{'Thresh':>6} | {'Acc':>7} | {'Prec':>7} | {'Recall':>7} | "
        f"{'F1':>7} | {'FP':>5} | {'FN':>5}"
    )
    print(header)
    print("-" * len(header))
    for _, r in results_df.iterrows():
        print(
            f"{r['threshold']:6.2f} | {r['accuracy']:7.4f} | {r['precision']:7.4f} | "
            f"{r['recall']:7.4f} | {r['f1_score']:7.4f} | "
            f"{int(r['false_positives']):5d} | {int(r['false_negatives']):5d}"
        )

    best_f1_row = results_df.loc[results_df["f1_score"].idxmax()]
    print(
        f"\nBest F1 threshold: {best_f1_row['threshold']:.2f} "
        f"(F1={best_f1_row['f1_score']:.4f}, Prec={best_f1_row['precision']:.4f}, "
        f"Recall={best_f1_row['recall']:.4f}, Acc={best_f1_row['accuracy']:.4f})"
    )

    recall_80 = results_df[results_df["recall"] >= 0.80]
    if recall_80.empty:
        print("No threshold achieved >= 80% FAKE recall on the validation set.")
    else:
        best_r80 = recall_80.sort_values(
            by=["precision", "f1_score", "threshold"], ascending=[False, False, False]
        ).iloc[0]
        print(
            f"Best precision with >= 80% recall: threshold={best_r80['threshold']:.2f} "
            f"(Prec={best_r80['precision']:.4f}, Recall={best_r80['recall']:.4f}, "
            f"F1={best_r80['f1_score']:.4f}, Acc={best_r80['accuracy']:.4f})"
        )

    print(f"\nSaved threshold table to: {csv_path}")
    print(f"Saved threshold plot to:  {plot_path}")
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze video-level classification thresholds on val.csv."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    analyze_thresholds(config, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
