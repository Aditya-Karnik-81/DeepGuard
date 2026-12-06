"""Pretrained face detection and crop extraction using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    """Represents a single detected face and its preprocessed RGB crop."""

    bbox: tuple[int, int, int, int]  # (x, y, width, height) in original image
    confidence: Optional[float]
    crop_rgb: np.ndarray  # (target_size, target_size, 3) uint8 RGB


class FaceDetector:
    """Detect and crop faces from BGR or RGB images using OpenCV."""

    def __init__(
        self,
        backend: str = "haar",
        target_size: int = 224,
        face_margin: float = 0.20,
        min_face_size: int = 40,
        max_faces_per_frame: int = 5,
        dnn_prototxt: Optional[str | Path] = None,
        dnn_model: Optional[str | Path] = None,
        dnn_confidence_threshold: float = 0.5,
    ) -> None:
        self.backend = backend.lower()
        self.target_size = target_size
        self.face_margin = max(0.0, float(face_margin))
        self.min_face_size = max(16, int(min_face_size))
        self.max_faces_per_frame = max(1, int(max_faces_per_frame))
        self.dnn_confidence_threshold = dnn_confidence_threshold

        self._cascade: Optional[cv2.CascadeClassifier] = None
        self._dnn_net = None

        if self.backend == "haar":
            cascade_filename = "haarcascade_frontalface_default.xml"
            candidate_paths: list[Path] = []
            cv2_data = getattr(cv2, "data", None)
            if cv2_data is not None and getattr(cv2_data, "haarcascades", None):
                candidate_paths.append(Path(cv2_data.haarcascades) / cascade_filename)
            candidate_paths.append(
                Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
            )

            cascade_path = next((p for p in candidate_paths if p.is_file()), None)
            if cascade_path is None:
                searched = ", ".join(str(p) for p in candidate_paths)
                raise FileNotFoundError(
                    f"OpenCV Haar cascade '{cascade_filename}' not found in any expected "
                    f"location: {searched}"
                )

            self._cascade = cv2.CascadeClassifier(str(cascade_path))
            if self._cascade.empty():
                raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        elif self.backend == "dnn":
            if not dnn_prototxt or not dnn_model:
                raise ValueError(
                    "DNN backend requires both `dnn_prototxt` and `dnn_model` paths."
                )
            prototxt_path = Path(dnn_prototxt)
            model_path = Path(dnn_model)
            if not prototxt_path.exists() or not model_path.exists():
                raise FileNotFoundError(
                    f"DNN model files not found: {prototxt_path}, {model_path}"
                )
            self._dnn_net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(model_path))
        else:
            raise ValueError(
                f"Unsupported face detector backend '{self.backend}'. Supported: haar, dnn."
            )

    def detect_faces(
        self, image: np.ndarray, is_rgb: bool = False
    ) -> list[FaceDetection]:
        """Detect faces in an image and return resized 224x224 RGB crops."""
        if image is None or image.size == 0 or image.ndim != 3:
            raise ValueError("Input image must be a non-empty 3-channel array.")

        bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if is_rgb else image
        rgb_image = image if is_rgb else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_h, img_w = rgb_image.shape[:2]

        raw_boxes: list[tuple[int, int, int, int, Optional[float]]] = []
        if self.backend == "haar":
            raw_boxes = self._detect_haar(bgr_image)
        elif self.backend == "dnn":
            raw_boxes = self._detect_dnn(bgr_image, img_w, img_h)

        # Sort largest faces first so primary subjects are prioritized.
        raw_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        raw_boxes = raw_boxes[: self.max_faces_per_frame]

        detections: list[FaceDetection] = []
        for x, y, w, h, conf in raw_boxes:
            crop = self._crop_and_resize(rgb_image, x, y, w, h)
            if crop is not None:
                detections.append(
                    FaceDetection(bbox=(x, y, w, h), confidence=conf, crop_rgb=crop)
                )
        return detections

    def _detect_haar(
        self, bgr_image: np.ndarray
    ) -> list[tuple[int, int, int, int, Optional[float]]]:
        assert self._cascade is not None
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        results: list[tuple[int, int, int, int, Optional[float]]] = []
        if len(faces) == 0:
            return results
        for x, y, w, h in faces:
            results.append((int(x), int(y), int(w), int(h), None))
        return results

    def _detect_dnn(
        self, bgr_image: np.ndarray, img_w: int, img_h: int
    ) -> list[tuple[int, int, int, int, Optional[float]]]:
        assert self._dnn_net is not None
        blob = cv2.dnn.blobFromImage(
            cv2.resize(bgr_image, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()
        results: list[tuple[int, int, int, int, Optional[float]]] = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.dnn_confidence_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([img_w, img_h, img_w, img_h])
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img_w, x2)
            y2 = min(img_h, y2)
            w, h = x2 - x1, y2 - y1
            if w >= self.min_face_size and h >= self.min_face_size:
                results.append((x1, y1, w, h, conf))
        return results

    def _crop_and_resize(
        self, rgb_image: np.ndarray, x: int, y: int, w: int, h: int
    ) -> Optional[np.ndarray]:
        img_h, img_w = rgb_image.shape[:2]
        pad_w = int(w * self.face_margin)
        pad_h = int(h * self.face_margin)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = rgb_image[y1:y2, x1:x2]
        interp = (
            cv2.INTER_AREA
            if crop.shape[0] > self.target_size or crop.shape[1] > self.target_size
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(crop, (self.target_size, self.target_size), interpolation=interp)
        return resized
