"""Generate architecture diagrams and experimental comparison charts for the DeepGuard report."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"


def _draw_flow_diagram(
    boxes: list[tuple[str, str]],
    title: str,
    output_path: Path,
    horizontal: bool = True,
) -> None:
    fig_w = max(11, len(boxes) * 2.1) if horizontal else 7.5
    fig_h = 3.4 if horizontal else max(5.5, len(boxes) * 1.15)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    n = len(boxes)
    if horizontal:
        ax.set_xlim(0, n * 2.2)
        ax.set_ylim(0, 2.2)
        for i, (heading, sub) in enumerate(boxes):
            x = i * 2.2 + 0.15
            rect = patches.FancyBboxPatch(
                (x, 0.55),
                1.7,
                1.05,
                boxstyle="round,pad=0.06,rounding_size=0.1",
                facecolor="#1e293b",
                edgecolor="#3b82f6",
                linewidth=1.6,
            )
            ax.add_patch(rect)
            ax.text(x + 0.85, 1.22, heading, ha="center", va="center", color="#f8fafc", fontsize=9.5, fontweight="bold")
            ax.text(x + 0.85, 0.82, sub, ha="center", va="center", color="#cbd5e1", fontsize=8)
            if i < n - 1:
                ax.annotate(
                    "",
                    xy=(x + 2.05, 1.07),
                    xytext=(x + 1.78, 1.07),
                    arrowprops=dict(arrowstyle="->", color="#60a5fa", lw=1.8),
                )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    else:
        ax.set_xlim(0, 6)
        ax.set_ylim(0, n * 1.3 + 0.4)
        for i, (heading, sub) in enumerate(boxes):
            y = (n - 1 - i) * 1.3 + 0.3
            rect = patches.FancyBboxPatch(
                (0.7, y),
                4.6,
                0.85,
                boxstyle="round,pad=0.05,rounding_size=0.1",
                facecolor="#1e293b",
                edgecolor="#3b82f6",
                linewidth=1.5,
            )
            ax.add_patch(rect)
            ax.text(3.0, y + 0.55, heading, ha="center", va="center", color="#f8fafc", fontsize=10, fontweight="bold")
            ax.text(3.0, y + 0.24, sub, ha="center", va="center", color="#cbd5e1", fontsize=8.5)
            if i < n - 1:
                ax.annotate(
                    "",
                    xy=(3.0, y - 0.36),
                    xytext=(3.0, y - 0.04),
                    arrowprops=dict(arrowstyle="->", color="#60a5fa", lw=1.8),
                )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_training_comparison(output_path: Path) -> None:
    exp_a = pd.read_csv(PROJECT_ROOT / "outputs" / "training_history.csv")
    exp_b = pd.read_csv(PROJECT_ROOT / "outputs" / "experiment_b" / "training_history.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(exp_a["epoch"], exp_a["val_loss"], marker="o", label="Exp A (Frozen Backbone)", color="#94a3b8", lw=2)
    axes[0].plot(exp_b["epoch"], exp_b["val_loss"], marker="s", label="Exp B (Fine-Tuned Last 2 Blocks)", color="#2563eb", lw=2)
    axes[0].set_title("Validation Loss: Experiment A vs Experiment B")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(exp_a["epoch"], exp_a["val_acc"] * 100.0, marker="o", label="Exp A (Frozen Backbone)", color="#94a3b8", lw=2)
    axes[1].plot(exp_b["epoch"], exp_b["val_acc"] * 100.0, marker="s", label="Exp B (Fine-Tuned Last 2 Blocks)", color="#2563eb", lw=2)
    axes[1].set_title("Validation Accuracy: Experiment A vs Experiment B")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(60, 90)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_metric_comparison(output_path: Path) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    exp_a_vals = [77.30, 76.38, 78.98, 77.66, 84.49]
    exp_b_vals = [90.19, 90.62, 89.64, 90.13, 96.23]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars_a = ax.bar(x - width / 2, exp_a_vals, width, label="Experiment A (Baseline)", color="#64748b")
    bars_b = ax.bar(x + width / 2, exp_b_vals, width, label="Experiment B (Fine-Tuned, Threshold 0.45)", color="#2563eb")

    for bar in bars_a:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)
    for bar in bars_b:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Score (%)")
    ax.set_title("Held-Out Video-Level Test Metrics: Experiment A vs Experiment B")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(65, 102)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    _draw_flow_diagram(
        [
            ("Video Upload", "MP4 / AVI / MOV"),
            ("Frame Sampling", "Uniform 16 Frames"),
            ("Face Detection", "OpenCV Haar + 20% Pad"),
            ("Preprocessing", "224x224 RGB + Norm"),
            ("EfficientNet-B0", "Exp B Fine-Tuned"),
            ("Aggregation", "Mean FAKE Prob >= 0.45"),
        ],
        title="DeepGuard End-to-End Video Deepfake Detection Architecture",
        output_path=FIGURES_DIR / "system_architecture.png",
        horizontal=True,
    )

    _draw_flow_diagram(
        [
            ("Raw HiDF Videos", "4,361 REAL + 4,361 FAKE"),
            ("Frame Extraction", "16 Uniform Frames / Video"),
            ("Haar Face Detector", "Min 40px, Max 5 Faces"),
            ("Crop & Resize", "224x224 RGB JPEG Crops"),
            ("Manifest & Splits", "70/15/15 by video_id"),
        ],
        title="DeepGuard Video Preprocessing & Leakage-Safe Splitting Pipeline",
        output_path=FIGURES_DIR / "preprocessing_pipeline.png",
        horizontal=True,
    )

    _draw_flow_diagram(
        [
            ("Input Tensor", "(B, 3, 224, 224)"),
            ("Frozen Blocks 0-6", "ImageNet Early Features"),
            ("Unfrozen Blocks 7-8", "LR = 1e-5 (Exp B)"),
            ("Global Avg Pool", "1,280-D Feature Vector"),
            ("Dropout + Linear", "LR = 1e-4, 2 Logits"),
            ("Softmax Inference", "P(FAKE) = softmax[:, 1]"),
        ],
        title="EfficientNet-B0 Partial Fine-Tuning Workflow (Experiment B)",
        output_path=FIGURES_DIR / "model_workflow.png",
        horizontal=False,
    )

    _plot_training_comparison(FIGURES_DIR / "training_comparison.png")
    _plot_metric_comparison(FIGURES_DIR / "experiment_comparison.png")
    print(f"Generated all report visuals in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
