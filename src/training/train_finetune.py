"""Experiment B: Partial EfficientNet-B0 fine-tuning for DeepGuard."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import load_config
from src.models.deepguard_model import DeepGuardModel, get_device
from src.training.train import (
    DeepGuardFaceDataset,
    _atomic_csv_save,
    _atomic_torch_save,
    _plot_history,
    _run_epoch,
    build_transforms,
    set_seed,
)


def _build_loaders(
    train_dataset: DeepGuardFaceDataset,
    val_dataset: DeepGuardFaceDataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:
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
    return train_loader, val_loader


def _prepare_finetune_model_and_optimizer(
    config: dict[str, Any],
    device: torch.device,
) -> tuple[DeepGuardModel, torch.optim.AdamW]:
    """Load Experiment A weights, unfreeze final blocks, and build 2-group AdamW."""
    paths_cfg = config["paths"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    init_ckpt = Path(paths_cfg["init_checkpoint"])
    if not init_ckpt.exists():
        raise FileNotFoundError(f"Initial checkpoint not found: {init_ckpt}")

    # Load model_state_dict only; optimizer/scheduler states are intentionally not restored.
    model, ckpt_meta = DeepGuardModel.from_checkpoint(str(init_ckpt), device=device)
    print(
        f"Loaded model weights from {init_ckpt} "
        f"(epoch={ckpt_meta.get('epoch')}, val_loss={ckpt_meta.get('val_loss')})"
    )

    model.freeze_feature_extractor()
    n_blocks = int(model_cfg.get("unfreeze_last_n_blocks", 2))
    model.unfreeze_last_blocks(n_blocks)
    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    param_stats = model.parameter_summary()
    print(
        f"Fine-tuning setup (unfreeze_last_n_blocks={n_blocks}) | "
        f"Total params: {param_stats['total_params']:,} | "
        f"Trainable params: {param_stats['trainable_params']:,}"
    )
    print(f"Trainable parameter tensors ({len(trainable_names)}):")
    for name in trainable_names:
        print(f"  - {name}")

    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    classifier_params = [p for p in model.classifier.parameters() if p.requires_grad]

    if not backbone_params or not classifier_params:
        raise RuntimeError("Both backbone and classifier trainable parameter groups must be non-empty.")

    backbone_ids = {id(p) for p in backbone_params}
    classifier_ids = {id(p) for p in classifier_params}
    if not backbone_ids.isdisjoint(classifier_ids):
        raise RuntimeError("Overlap detected between backbone and classifier parameter groups.")

    all_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if (backbone_ids | classifier_ids) != all_trainable_ids:
        raise RuntimeError("Not all trainable parameters are assigned to an optimizer group.")

    backbone_lr = float(train_cfg.get("backbone_lr", 1e-5))
    classifier_lr = float(train_cfg.get("classifier_lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": classifier_params, "lr": classifier_lr, "weight_decay": weight_decay},
        ]
    )
    print(
        f"Optimizer AdamW groups verified: "
        f"backbone={sum(p.numel() for p in backbone_params):,} params (lr={backbone_lr:.1e}), "
        f"classifier={sum(p.numel() for p in classifier_params):,} params (lr={classifier_lr:.1e})"
    )
    return model, optimizer


def train_finetune(
    config: dict[str, Any],
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    verify_only: bool = False,
) -> Optional[Path]:
    """Run Experiment B partial fine-tuning using train.csv and val.csv only."""
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    paths_cfg = config["paths"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    target_size = int(config["preprocessing"].get("target_size", 224))

    splits_dir = Path(paths_cfg["splits_dir"])
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    for p in (train_csv, val_csv):
        if not p.exists():
            raise FileNotFoundError(f"Required split manifest not found: {p}")

    train_dataset = DeepGuardFaceDataset(
        train_csv, transform=build_transforms(target_size=target_size, is_train=True)
    )
    val_dataset = DeepGuardFaceDataset(
        val_csv, transform=build_transforms(target_size=target_size, is_train=False)
    )
    print(f"Loaded train.csv ({len(train_dataset)} crops) and val.csv ({len(val_dataset)} crops).")

    device = get_device(prefer_cuda=True)
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    model, optimizer = _prepare_finetune_model_and_optimizer(config, device=device)

    if verify_only:
        print("Verification complete (--verify-only). Training was not started.")
        return None

    checkpoints_dir = Path(paths_cfg["checkpoints_dir"])
    outputs_dir = Path(paths_cfg["outputs_dir"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(epochs_override or train_cfg.get("epochs", 15))
    batch_size = int(batch_size_override or train_cfg.get("batch_size", 32))
    fallback_batch_size = int(train_cfg.get("fallback_batch_size", 16))
    num_workers = int(train_cfg.get("num_workers", 4))
    pin_memory = device.type == "cuda"

    train_loader, val_loader = _build_loaders(
        train_dataset, val_dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory
    )

    criterion = nn.CrossEntropyLoss()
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
    checkpoint_payload: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        try:
            train_loss, train_acc = _run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                desc=f"ExpB Epoch {epoch}/{epochs} [Train]",
            )
            val_loss, val_acc = _run_epoch(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                scaler=None,
                use_amp=use_amp,
                desc=f"ExpB Epoch {epoch}/{epochs} [Val]",
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch_size > fallback_batch_size:
                print(
                    f"WARNING: CUDA OOM at batch_size={batch_size}; "
                    f"clearing cache and falling back to batch_size={fallback_batch_size}."
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch_size = fallback_batch_size
                train_loader, val_loader = _build_loaders(
                    train_dataset,
                    val_dataset,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )
                train_loss, train_acc = _run_epoch(
                    model,
                    train_loader,
                    criterion,
                    device,
                    optimizer=optimizer,
                    scaler=scaler,
                    use_amp=use_amp,
                    desc=f"ExpB Epoch {epoch}/{epochs} [Train]",
                )
                val_loss, val_acc = _run_epoch(
                    model,
                    val_loader,
                    criterion,
                    device,
                    optimizer=None,
                    scaler=None,
                    use_amp=use_amp,
                    desc=f"ExpB Epoch {epoch}/{epochs} [Val]",
                )
            else:
                raise

        backbone_lr = float(optimizer.param_groups[0]["lr"])
        classifier_lr = float(optimizer.param_groups[1]["lr"])
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "backbone_lr": backbone_lr,
                "classifier_lr": classifier_lr,
            }
        )
        _atomic_csv_save(pd.DataFrame(history), history_csv)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR(bb/cls): {backbone_lr:.2e}/{classifier_lr:.2e}"
        )

        improved = val_loss < (best_val_loss - min_delta)
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint_payload = {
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

    if checkpoint_payload:
        _atomic_torch_save(checkpoint_payload, final_ckpt_path)

    history_df = pd.DataFrame(history)
    _atomic_csv_save(history_df, history_csv)
    _plot_history(history_df, outputs_dir / "training_curves.png")

    print(
        f"\nExperiment B complete.\n"
        f"  Best checkpoint:   {best_ckpt_path} (best_val_loss={best_val_loss:.4f})\n"
        f"  Latest checkpoint: {latest_ckpt_path}\n"
        f"  Final checkpoint:  {final_ckpt_path}\n"
        f"  History CSV:       {history_csv}\n"
        f"  Training curves:   {outputs_dir / 'training_curves.png'}"
    )
    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment B: Partial EfficientNet-B0 fine-tuning."
    )
    parser.add_argument("--config", type=str, default="configs/finetune_config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify checkpoint loading, trainable parameters, and optimizer groups without training.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    train_finetune(
        config,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        verify_only=args.verify_only,
    )


if __name__ == "__main__":
    main()
