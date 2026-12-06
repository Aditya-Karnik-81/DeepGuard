"""Evaluate the best saved DeepGuard checkpoint on the untouched test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix (Face / Frame Level)",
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
    ax.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Face / Frame Level)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    config: dict[str, Any],
    checkpoint_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Evaluate a trained DeepGuard checkpoint on datasets/splits/test.csv."""
    paths_cfg = config["paths"]
    train_cfg = config["training"]
    target_size = int(config["preprocessing"].get("target_size", 224))

    ckpt_path = Path(checkpoint_path or Path(paths_cfg["checkpoints_dir"]) / "best_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    splits_dir = Path(paths_cfg["splits_dir"])
    outputs_dir = Path(paths_cfg["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = DeepGuardFaceDataset(
        splits_dir / "test.csv",
        transform=build_transforms(target_size=target_size, is_train=False),
    )

    device = get_device(prefer_cuda=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
    )

    model, _ = DeepGuardModel.from_checkpoint(str(ckpt_path), device=device)

    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs_fake: list[float] = []

    with torch.inference_mode():
        for images, labels in tqdm(test_loader, desc="Evaluating test set"):
            images = images.to(device, non_blocking=True)
            probs = model.predict_proba(images).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs_fake.extend(probs[:, 1].tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs_fake)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    roc_auc: float | None = None
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        _plot_roc_curve(y_true, y_prob, roc_auc, outputs_dir / "roc_curve.png")

    _plot_confusion_matrix(cm, outputs_dir / "confusion_matrix.png")

    cls_report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
        zero_division=0,
    )

    metrics = {
        "evaluation_scope": "image_or_face_level",
        "limitation_note": (
            "These metrics are computed at the individual face/frame level and do not "
            "establish video-level generalization on their own."
        ),
        "checkpoint": ckpt_path.as_posix(),
        "num_test_samples": int(len(y_true)),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }

    metrics_path = outputs_dir / "evaluation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== DeepGuard Test Evaluation (Face / Frame Level) ===")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Samples:    {len(y_true)}")
    print(f"Accuracy:   {acc:.4f}")
    print(f"Precision:  {prec:.4f}")
    print(f"Recall:     {rec:.4f}")
    print(f"F1-Score:   {f1:.4f}")
    print(f"ROC-AUC:    {roc_auc:.4f}" if roc_auc is not None else "ROC-AUC:    N/A (single class)")
    print("\nConfusion Matrix (rows=true [REAL, FAKE], cols=pred [REAL, FAKE]):")
    print(cm)
    print("\nClassification Report:")
    print(cls_report)
    print(f"NOTE: {metrics['limitation_note']}")
    print(f"Saved metrics to {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeepGuard on test split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    evaluate_model(config, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
