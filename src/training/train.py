"""PyTorch training pipeline for DeepGuard."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src import load_config
from src.models.deepguard_model import DeepGuardModel, get_device

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(target_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Build ImageNet-compatible transforms (augmentations applied only for training)."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((target_size, target_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class DeepGuardFaceDataset(Dataset):
    """Lazy-loading PyTorch Dataset backed by a split CSV manifest."""

    def __init__(
        self,
        manifest_csv: str | Path,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.manifest_path = Path(manifest_csv)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {self.manifest_path}")
        self.df = pd.read_csv(self.manifest_path)
        if self.df.empty:
            raise ValueError(f"Split manifest is empty: {self.manifest_path}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        img_path = Path(row["processed_image_path"])
        label = int(row["label"])
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        tensor = self.transform(rgb_img) if self.transform else transforms.ToTensor()(rgb_img)
        return tensor, label


def _run_epoch(
    model: DeepGuardModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    desc: str = "Train",
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                assert optimizer is not None
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Atomically write a PyTorch checkpoint via a temporary file."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


def _atomic_csv_save(df: pd.DataFrame, target_path: Path) -> None:
    """Atomically write a DataFrame to CSV via a temporary file."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def _plot_history(history_df: pd.DataFrame, output_path: Path) -> None:
    """Save training and validation loss/accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_acc"], label="Train Acc", marker="o")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], label="Val Acc", marker="s")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    config: dict[str, Any],
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    lr_override: Optional[float] = None,
) -> Path:
    """Train DeepGuardModel using train/val splits and save best + final checkpoints."""
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    paths_cfg = config["paths"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    target_size = int(config["preprocessing"].get("target_size", 224))

    batch_size = int(batch_size_override or train_cfg.get("batch_size", 32))
    epochs = int(epochs_override or train_cfg.get("epochs", 15))
    lr = float(lr_override or train_cfg.get("learning_rate", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    num_workers = int(train_cfg.get("num_workers", 4))

    splits_dir = Path(paths_cfg["splits_dir"])
    checkpoints_dir = Path(paths_cfg["checkpoints_dir"])
    outputs_dir = Path(paths_cfg["outputs_dir"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = DeepGuardFaceDataset(
        splits_dir / "train.csv",
        transform=build_transforms(target_size=target_size, is_train=True),
    )
    val_dataset = DeepGuardFaceDataset(
        splits_dir / "val.csv",
        transform=build_transforms(target_size=target_size, is_train=False),
    )

    device = get_device(prefer_cuda=True)
    pin_memory = device.type == "cuda"
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = DeepGuardModel(
        backbone=model_cfg.get("backbone", "efficientnet_b0"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", True)),
        unfreeze_last_n_blocks=int(model_cfg.get("unfreeze_last_n_blocks", 0)),
    ).to(device)

    param_stats = model.parameter_summary()
    print(
        f"Training on {device} (AMP={use_amp}) | "
        f"Total params: {param_stats['total_params']:,} | "
        f"Trainable params: {param_stats['trainable_params']:,}"
    )

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    scheduler_name = str(train_cfg.get("scheduler", "cosine")).lower()
    if scheduler_name == "reduce_on_plateau":
        scheduler: Any = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("min_lr", 1e-6))
        )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    best_val_loss = float("inf")
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    epochs_without_improvement = 0
    best_ckpt_path = checkpoints_dir / "best_model.pt"
    latest_ckpt_path = checkpoints_dir / "latest_model.pt"
    final_ckpt_path = checkpoints_dir / "final_model.pt"
    history_csv = outputs_dir / "training_history.csv"

    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{epochs} [Train]",
        )
        val_loss, val_acc = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{epochs} [Val]",
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler_name == "reduce_on_plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
            }
        )
        _atomic_csv_save(pd.DataFrame(history), history_csv)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.2e}"
        )

        improved = val_loss < (best_val_loss - min_delta)
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint_payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "model_config": model_cfg,
        }

        _atomic_torch_save(checkpoint_payload, latest_ckpt_path)
        if improved:
            _atomic_torch_save(checkpoint_payload, best_ckpt_path)

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered after {epoch} epochs "
                f"(no val_loss improvement > {min_delta} for {patience} epochs)."
            )
            break

    _atomic_torch_save(checkpoint_payload, final_ckpt_path)

    history_df = pd.DataFrame(history)
    _atomic_csv_save(history_df, history_csv)
    _plot_history(history_df, outputs_dir / "training_curves.png")

    print(
        f"\nTraining complete.\n"
        f"  Best checkpoint:   {best_ckpt_path} (best_val_loss={best_val_loss:.4f})\n"
        f"  Latest checkpoint: {latest_ckpt_path}\n"
        f"  Final checkpoint:  {final_ckpt_path}\n"
        f"  History CSV:       {history_csv}\n"
        f"  Training curves:   {outputs_dir / 'training_curves.png'}"
    )
    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepGuard deepfake classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_model(
        config,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        lr_override=args.lr,
    )


if __name__ == "__main__":
    main()
