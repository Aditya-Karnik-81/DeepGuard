"""Video-level evaluation of the best saved DeepGuard checkpoint on test.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import CLASS_NAMES, load_config
from src.models.deepguard_model import DeepGuardModel, get_device
from src.training.train import DeepGuardFaceDataset, build_transforms


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Video Label",
        xlabel="Predicted Video Label",
        title="Confusion Matrix (Video Level - Mean FAKE Prob)",
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_roc_curve(
    y_true: np.ndarray, y_prob_fake: np.ndarray, roc_auc: float, output_path: Path
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob_fake)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fpr, tpr, label=f"Video ROC Curve (AUC = {roc_auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Video Level - Mean FAKE Prob)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_video_level(
    config: dict[str, Any],
    checkpoint_path: Optional[str | Path] = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Aggregate frame/face predictions by video_id and compute video-level metrics."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must be in [0.0, 1.0], got {threshold}")

    paths_cfg = config["paths"]
    train_cfg = config["training"]
    target_size = int(config["preprocessing"].get("target_size", 224))

    ckpt_path = Path(checkpoint_path or Path(paths_cfg["checkpoints_dir"]) / "best_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    splits_dir = Path(paths_cfg["splits_dir"])
    test_csv_path = splits_dir / "test.csv"
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test split manifest not found: {test_csv_path}")

    outputs_dir = Path(paths_cfg["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = DeepGuardFaceDataset(
        test_csv_path,
        transform=build_transforms(target_size=target_size, is_train=False),
    )

    required_cols = {"video_id", "label"}
    missing_cols = required_cols - set(test_dataset.df.columns)
    if missing_cols:
        raise ValueError(f"Test manifest missing required columns: {missing_cols}")

    device = get_device(prefer_cuda=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
    )

    model, _ = DeepGuardModel.from_checkpoint(str(ckpt_path), device=device)
    model.eval()

    frame_fake_probs: list[float] = []
    with torch.inference_mode():
        for images, _ in tqdm(test_loader, desc="Video-level inference on test set"):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            frame_fake_probs.extend(probs.cpu().tolist())

    if len(frame_fake_probs) != len(test_dataset.df):
        raise RuntimeError(
            f"Prediction count ({len(frame_fake_probs)}) does not match "
            f"test manifest row count ({len(test_dataset.df)})."
        )

    sample_ids = (
        test_dataset.df["sample_id"].astype(str)
        if "sample_id" in test_dataset.df.columns
        else pd.Series([f"sample_{i}" for i in range(len(test_dataset.df))])
    )

    frame_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "video_id": test_dataset.df["video_id"].astype(str),
            "true_label": test_dataset.df["label"].astype(int),
            "fake_prob": frame_fake_probs,
        }
    )

    # Validate label consistency within every video_id.
    label_nunique = frame_df.groupby("video_id")["true_label"].nunique()
    conflicting = label_nunique[label_nunique > 1]
    if not conflicting.empty:
        raise ValueError(
            f"Conflicting ground-truth labels found for {len(conflicting)} video_id(s): "
            f"{list(conflicting.index[:5])}"
        )

    video_df = (
        frame_df.groupby("video_id", as_index=False, sort=True)
        .agg(
            true_label=("true_label", "first"),
            num_frames=("fake_prob", "count"),
            mean_fake_probability=("fake_prob", "mean"),
            max_fake_probability=("fake_prob", "max"),
            min_fake_probability=("fake_prob", "min"),
        )
    )
    if video_df.empty:
        raise ValueError("No videos found after grouping test predictions.")

    video_df["true_label_name"] = video_df["true_label"].map(CLASS_NAMES)
    video_df["predicted_label"] = (video_df["mean_fake_probability"] >= threshold).astype(int)
    video_df["predicted_label_name"] = video_df["predicted_label"].map(CLASS_NAMES)
    video_df["correct"] = video_df["predicted_label"] == video_df["true_label"]

    video_preds_path = outputs_dir / "video_predictions.csv"
    video_df.to_csv(video_preds_path, index=False)

    y_true = video_df["true_label"].to_numpy()
    y_pred = video_df["predicted_label"].to_numpy()
    y_prob = video_df["mean_fake_probability"].to_numpy()

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    roc_auc: Optional[float] = None
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        _plot_roc_curve(y_true, y_prob, roc_auc, outputs_dir / "video_roc_curve.png")

    _plot_confusion_matrix(cm, outputs_dir / "video_confusion_matrix.png")

    cls_report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
        zero_division=0,
    )

    metrics = {
        "evaluation_scope": "video_level",
        "aggregation_method": "mean_fake_probability_across_frames",
        "limitation_note": (
            "Video-level metrics are aggregated from frame/face probabilities and are not "
            "directly interchangeable with individual frame-level metrics."
        ),
        "checkpoint": ckpt_path.as_posix(),
        "threshold": float(threshold),
        "num_videos_evaluated": int(len(video_df)),
        "total_frames_evaluated": int(len(frame_df)),
        "mean_frames_per_video": float(video_df["num_frames"].mean()),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }

    metrics_path = outputs_dir / "video_evaluation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== DeepGuard Video-Level Test Evaluation ===")
    print(f"Checkpoint:           {ckpt_path}")
    print(f"Videos evaluated:     {len(video_df)} (total frames: {len(frame_df)}, "
          f"avg {video_df['num_frames'].mean():.2f} frames/video)")
    print(f"Threshold:            {threshold:.2f} (aggregation: mean FAKE probability)")
    print(f"Accuracy:             {acc:.4f}")
    print(f"Precision:            {prec:.4f}")
    print(f"Recall:               {rec:.4f}")
    print(f"F1-Score:             {f1:.4f}")
    print(
        f"ROC-AUC:              {roc_auc:.4f}"
        if roc_auc is not None
        else "ROC-AUC:              N/A (single class)"
    )
    print("\nVideo Confusion Matrix (rows=true [REAL, FAKE], cols=pred [REAL, FAKE]):")
    print(cm)
    print("\nVideo-Level Classification Report:")
    print(cls_report)
    print(f"Saved video predictions to: {video_preds_path}")
    print(f"Saved video metrics to:     {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Video-level evaluation on DeepGuard test split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    config = load_config(args.config)
    evaluate_video_level(
        config,
        checkpoint_path=args.checkpoint,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
