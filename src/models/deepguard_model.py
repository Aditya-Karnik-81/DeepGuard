"""DeepGuard PyTorch model architecture built on torchvision backbones."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES: dict[int, str] = {0: "REAL", 1: "FAKE"}


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device when available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DeepGuardModel(nn.Module):
    """Modular binary deepfake classifier returning raw 2-class logits.

    Class mapping:
        0 -> REAL
        1 -> FAKE
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        num_classes: int = 2,
        dropout: float = 0.3,
        freeze_backbone: bool = True,
        unfreeze_last_n_blocks: int = 0,
    ) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError(f"DeepGuardModel expects 2 classes (REAL/FAKE), got {num_classes}")

        self.backbone_name = backbone.lower()
        self.num_classes = num_classes
        self.class_names = CLASS_NAMES

        self.features, self.avgpool, in_features = self._build_backbone(
            self.backbone_name, pretrained=pretrained
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )

        if freeze_backbone:
            self.freeze_feature_extractor()
            if unfreeze_last_n_blocks > 0:
                self.unfreeze_last_blocks(unfreeze_last_n_blocks)

    @staticmethod
    def _build_backbone(
        backbone_name: str, pretrained: bool
    ) -> tuple[nn.Module, nn.Module, int]:
        """Instantiate a torchvision backbone and expose its feature extractor."""
        if backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            in_features = base.classifier[1].in_features
            return base.features, base.avgpool, in_features

        if backbone_name == "efficientnet_b2":
            weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b2(weights=weights)
            in_features = base.classifier[1].in_features
            return base.features, base.avgpool, in_features

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            base = models.resnet50(weights=weights)
            in_features = base.fc.in_features
            features = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
            return features, base.avgpool, in_features

        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. "
            "Supported: efficientnet_b0, efficientnet_b2, resnet50."
        )

    def freeze_feature_extractor(self) -> None:
        """Freeze all feature extractor parameters so only the head trains."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_feature_extractor(self) -> None:
        """Unfreeze the entire feature extractor for full fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True

    def unfreeze_last_blocks(self, n_blocks: int) -> None:
        """Unfreeze the last `n_blocks` sequential blocks of the feature extractor."""
        if n_blocks <= 0:
            return
        if not isinstance(self.features, nn.Sequential):
            raise TypeError("Block-wise unfreezing requires an nn.Sequential feature extractor.")
        blocks = list(self.features.children())
        for block in blocks[-n_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    def parameter_summary(self) -> dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits of shape (batch_size, 2)."""
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        return logits

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute softmax probabilities from logits for inference only."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
    ) -> tuple["DeepGuardModel", dict]:
        """Load model weights and metadata from a saved training checkpoint."""
        target_device = device or get_device()
        checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
        model_cfg = checkpoint.get("model_config", {})
        model = cls(
            backbone=model_cfg.get("backbone", "efficientnet_b0"),
            pretrained=False,
            num_classes=model_cfg.get("num_classes", 2),
            dropout=model_cfg.get("dropout", 0.3),
            freeze_backbone=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(target_device)
        model.eval()
        return model, checkpoint
