"""Video inference and frame-level aggregation for DeepGuard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image
import torch

from src import CLASS_NAMES, load_config
from src.models.deepguard_model import DeepGuardModel, get_device
from src.preprocessing.face_detector import FaceDetector
from src.preprocessing.video_processor import extract_faces_from_video
from src.training.train import build_transforms

DISCLAIMER = (
    "Research classification output only; uncalibrated model probabilities "
    "are not definitive proof of authenticity or manipulation."
)


class VideoPredictor:
    """Extract video frames, classify detected faces, and aggregate video-level scores."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: Optional[dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config or load_config()
        prep_cfg = self.config["preprocessing"]
        self.inf_cfg = self.config["inference"]
        self.supported_extensions = {
            ext.lower()
            for ext in prep_cfg.get("supported_video_extensions", [".mp4", ".mov"])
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

    def predict(
        self,
        video_path: str | Path,
        frames_per_video: Optional[int] = None,
        frame_interval: Optional[int] = None,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Run frame-level face classification and aggregate into a video-level summary."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        if path.suffix.lower() not in self.supported_extensions:
            raise ValueError(
                f"Unsupported video extension '{path.suffix}'. "
                f"Supported: {sorted(self.supported_extensions)}"
            )

        n_frames = frames_per_video or int(self.inf_cfg.get("frames_per_video", 16))
        interval = frame_interval if frame_interval is not None else self.inf_cfg.get("frame_interval")

        face_records, video_info = extract_faces_from_video(
            video_path=path,
            face_detector=self.face_detector,
            frames_per_video=n_frames,
            frame_interval=interval,
        )

        if not face_records:
            return {
                "video_path": path.as_posix(),
                "video_info": video_info,
                "num_frames_sampled": video_info["frames_sampled"],
                "num_frames_with_faces": 0,
                "num_faces_analyzed": 0,
                "video_summary": {
                    "status": "NO_FACES_DETECTED",
                    "predicted_label": None,
                    "aggregation_method": "mean_fake_prob_across_faces",
                    "mean_fake_probability": None,
                },
                "suspicious_frames": [],
                "frame_predictions": [],
                "disclaimer": DISCLAIMER,
            }

        all_probs: list[list[float]] = []
        for start in range(0, len(face_records), batch_size):
            chunk = face_records[start : start + batch_size]
            tensors = torch.stack(
                [self.transform(Image.fromarray(rec["crop_rgb"])) for rec in chunk]
            ).to(self.device)
            probs = self.model.predict_proba(tensors).cpu().tolist()
            all_probs.extend(probs)

        suspicious_threshold = float(self.inf_cfg.get("suspicious_threshold", 0.65))
        video_fake_threshold = float(self.inf_cfg.get("video_fake_threshold", 0.50))
        min_faces = int(self.inf_cfg.get("min_faces_for_summary", 3))

        frame_predictions: list[dict[str, Any]] = []
        suspicious_frames: list[dict[str, Any]] = []
        fake_probs: list[float] = []
        frames_with_faces: set[int] = set()

        for rec, prob_pair in zip(face_records, all_probs):
            real_prob, fake_prob = float(prob_pair[0]), float(prob_pair[1])
            pred_idx = 1 if fake_prob >= 0.5 else 0
            fake_probs.append(fake_prob)
            frames_with_faces.add(rec["frame_number"])

            entry = {
                "frame_number": rec["frame_number"],
                "timestamp_sec": rec["timestamp_sec"],
                "face_index": rec["face_index"],
                "bbox": list(rec["bbox"]),
                "real_probability": round(real_prob, 4),
                "fake_probability": round(fake_prob, 4),
                "predicted_label": CLASS_NAMES[pred_idx],
            }
            frame_predictions.append(entry)
            if fake_prob >= suspicious_threshold:
                suspicious_frames.append(entry)

        mean_fake = sum(fake_probs) / len(fake_probs)
        max_fake = max(fake_probs)

        # Avoid labeling a video FAKE from a single isolated frame or too few faces.
        if len(fake_probs) < min_faces:
            status = "LOW_FACE_COUNT"
            video_label = None
        else:
            status = "OK"
            video_label = CLASS_NAMES[1] if mean_fake >= video_fake_threshold else CLASS_NAMES[0]

        suspicious_frames.sort(key=lambda x: x["fake_probability"], reverse=True)

        return {
            "video_path": path.as_posix(),
            "video_info": video_info,
            "num_frames_sampled": video_info["frames_sampled"],
            "num_frames_with_faces": len(frames_with_faces),
            "num_faces_analyzed": len(frame_predictions),
            "video_summary": {
                "status": status,
                "predicted_label": video_label,
                "aggregation_method": "mean_fake_prob_across_faces",
                "mean_fake_probability": round(mean_fake, 4),
                "max_fake_probability": round(max_fake, 4),
                "video_fake_threshold": video_fake_threshold,
                "min_faces_required": min_faces,
            },
            "suspicious_frames": suspicious_frames,
            "frame_predictions": frame_predictions,
            "disclaimer": DISCLAIMER,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepGuard inference on a video.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video.")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best_model.pt", help="Model checkpoint."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--frames", type=int, default=None, help="Frames to sample per video.")
    parser.add_argument("--interval", type=int, default=None, help="Frame sampling interval.")
    args = parser.parse_args()

    config = load_config(args.config)
    predictor = VideoPredictor(checkpoint_path=args.checkpoint, config=config)
    result = predictor.predict(
        args.video, frames_per_video=args.frames, frame_interval=args.interval
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
