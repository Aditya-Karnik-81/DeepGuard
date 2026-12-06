"""Standalone image inference for DeepGuard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import cv2
from PIL import Image
import torch

from src import CLASS_NAMES, load_config
from src.models.deepguard_model import DeepGuardModel, get_device
from src.preprocessing.face_detector import FaceDetector
from src.training.train import build_transforms

DISCLAIMER = (
    "Research classification output only; uncalibrated model probabilities "
    "are not definitive proof of authenticity or manipulation."
)


class ImagePredictor:
    """Predict REAL/FAKE probabilities for faces detected in a standalone image."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: Optional[dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config or load_config()
        prep_cfg = self.config["preprocessing"]
        self.supported_extensions = {
            ext.lower()
            for ext in prep_cfg.get(
                "supported_image_extensions", [".jpg", ".jpeg", ".png", ".webp"]
            )
        }
        self.device = device or get_device(prefer_cuda=True)
        self.model, _ = DeepGuardModel.from_checkpoint(str(checkpoint_path), device=self.device)
        self.target_size = int(prep_cfg.get("target_size", 224))
        self.transform = build_transforms(target_size=self.target_size, is_train=False)
        self.face_detector = FaceDetector(
            backend=prep_cfg.get("face_detector_backend", "haar"),
            target_size=self.target_size,
            face_margin=prep_cfg.get("face_margin", 0.20),
            min_face_size=prep_cfg.get("min_face_size", 40),
            max_faces_per_frame=prep_cfg.get("max_faces_per_frame", 5),
            dnn_prototxt=prep_cfg.get("dnn_prototxt"),
            dnn_model=prep_cfg.get("dnn_model"),
        )

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        """Run face detection and classification on a single image file."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() not in self.supported_extensions:
            raise ValueError(
                f"Unsupported image extension '{path.suffix}'. "
                f"Supported: {sorted(self.supported_extensions)}"
            )

        # Use Pillow for broad format support (including WEBP) then convert to RGB.
        with Image.open(path) as img:
            rgb_image = img.convert("RGB")
        import numpy as np

        rgb_array = np.array(rgb_image)
        detections = self.face_detector.detect_faces(rgb_array, is_rgb=True)

        if not detections:
            return {
                "image_path": path.as_posix(),
                "num_faces_detected": 0,
                "faces": [],
                "summary": {
                    "status": "NO_FACES_DETECTED",
                    "predicted_label": None,
                    "mean_fake_probability": None,
                    "max_fake_probability": None,
                },
                "disclaimer": DISCLAIMER,
            }

        batch_tensors = torch.stack(
            [self.transform(Image.fromarray(det.crop_rgb)) for det in detections]
        ).to(self.device)

        probs = self.model.predict_proba(batch_tensors).cpu().tolist()
        face_results: list[dict[str, Any]] = []
        fake_probs: list[float] = []

        for idx, (det, prob_pair) in enumerate(zip(detections, probs)):
            real_prob, fake_prob = float(prob_pair[0]), float(prob_pair[1])
            pred_idx = 1 if fake_prob >= 0.5 else 0
            fake_probs.append(fake_prob)
            face_results.append(
                {
                    "face_index": idx,
                    "bbox": list(det.bbox),
                    "real_probability": round(real_prob, 4),
                    "fake_probability": round(fake_prob, 4),
                    "predicted_label": CLASS_NAMES[pred_idx],
                }
            )

        mean_fake = sum(fake_probs) / len(fake_probs)
        max_fake = max(fake_probs)
        summary_label = CLASS_NAMES[1] if mean_fake >= 0.5 else CLASS_NAMES[0]

        return {
            "image_path": path.as_posix(),
            "num_faces_detected": len(face_results),
            "faces": face_results,
            "summary": {
                "status": "OK",
                "predicted_label": summary_label,
                "aggregation_method": "mean_fake_prob_across_faces",
                "mean_fake_probability": round(mean_fake, 4),
                "max_fake_probability": round(max_fake, 4),
            },
            "disclaimer": DISCLAIMER,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepGuard inference on an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best_model.pt", help="Model checkpoint."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    predictor = ImagePredictor(checkpoint_path=args.checkpoint, config=config)
    result = predictor.predict(args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
