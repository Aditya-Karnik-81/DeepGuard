"""Video frame sampling and face-crop extraction pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import CLASS_NAMES, load_config
from src.preprocessing.dataset_builder import discover_raw_videos
from src.preprocessing.face_detector import FaceDetector


@dataclass
class ClassProcessingStats:
    """Per-class preprocessing counters."""

    selected: int = 0
    skipped_resumed: int = 0
    successful: int = 0
    no_face: int = 0
    failed: int = 0
    faces_saved: int = 0


@dataclass
class VideoProcessingStats:
    """Summary statistics from preprocessing a collection of videos."""

    total_videos: int = 0
    skipped_resumed: int = 0
    processed_videos: int = 0
    corrupted_videos: int = 0
    no_face_videos: int = 0
    total_frames_sampled: int = 0
    total_faces_saved: int = 0
    per_class: dict[int, ClassProcessingStats] | None = None


def compute_sample_frame_indices(
    total_frames: int,
    frames_per_video: Optional[int] = 16,
    frame_interval: Optional[int] = None,
) -> list[int]:
    """Select frame indices to extract without decoding every frame unnecessarily."""
    if total_frames <= 0:
        return []

    if frame_interval is not None and frame_interval > 0:
        indices = list(range(0, total_frames, frame_interval))
        if frames_per_video is not None and frames_per_video > 0:
            indices = indices[:frames_per_video]
        return indices

    count = max(1, int(frames_per_video or 16))
    if total_frames <= count:
        return list(range(total_frames))

    return np.linspace(0, total_frames - 1, num=count, dtype=int).tolist()


def extract_faces_from_video(
    video_path: Path,
    face_detector: FaceDetector,
    frames_per_video: Optional[int] = 16,
    frame_interval: Optional[int] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract sampled frames and detect faces from a single video.

    Returns:
        (face_records, video_info)
        Each record contains: frame_number, timestamp_sec, face_index, crop_rgb, bbox.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Unable to open video file: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames <= 0:
            # Fallback: probe sequential frames if container header lacks frame count.
            probed_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                probed_frames.append(frame)
            if not probed_frames:
                raise IOError(f"Video contains zero readable frames: {video_path}")
            total_frames = len(probed_frames)
            indices = compute_sample_frame_indices(
                total_frames, frames_per_video=frames_per_video, frame_interval=frame_interval
            )
            sampled_pairs = [(idx, probed_frames[idx]) for idx in indices]
        else:
            indices = compute_sample_frame_indices(
                total_frames, frames_per_video=frames_per_video, frame_interval=frame_interval
            )
            sampled_pairs = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    sampled_pairs.append((idx, frame))

        if not sampled_pairs:
            raise IOError(f"Failed to decode any sampled frames from: {video_path}")

        records: list[dict[str, Any]] = []
        for frame_idx, frame_bgr in sampled_pairs:
            detections = face_detector.detect_faces(frame_bgr, is_rgb=False)
            timestamp_sec = round(frame_idx / fps, 3) if fps > 0 else 0.0
            for face_idx, det in enumerate(detections):
                records.append(
                    {
                        "frame_number": int(frame_idx),
                        "timestamp_sec": timestamp_sec,
                        "face_index": face_idx,
                        "crop_rgb": det.crop_rgb,
                        "bbox": det.bbox,
                    }
                )

        video_info = {
            "fps": fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "frames_sampled": len(sampled_pairs),
        }
        return records, video_info
    finally:
        cap.release()


def _atomic_write_csv(rows: list[dict[str, Any]], target_path: Path) -> None:
    """Write rows to CSV via a temporary file so interruptions never corrupt existing data."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    if "sample_id" in df.columns:
        df = df.drop_duplicates(subset=["sample_id"], keep="last")
    elif "video_id" in df.columns:
        df = df.drop_duplicates(subset=["video_id"], keep="last")
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def preprocess_video_dataset(
    config: dict[str, Any],
    max_videos: Optional[int] = None,
    max_videos_per_class: Optional[int] = None,
    resume: bool = True,
    save_every: int = 50,
) -> tuple[pd.DataFrame, VideoProcessingStats]:
    """Run face extraction across all discovered raw videos and save manifest CSV."""
    paths_cfg = config["paths"]
    prep_cfg = config["preprocessing"]

    processed_dir = Path(paths_cfg["processed_dir"])
    manifest_path = Path(paths_cfg["processed_manifest"])
    error_log_path = processed_dir / "preprocessing_errors.csv"
    processed_dir.mkdir(parents=True, exist_ok=True)
    for label_name in CLASS_NAMES.values():
        (processed_dir / label_name).mkdir(parents=True, exist_ok=True)

    video_df, discovery_summary = discover_raw_videos(config, validate_videos=False)
    print(f"Discovered {len(video_df)} video entries from raw dataset.")
    if discovery_summary.get("missing_files", 0) > 0:
        print(f"WARNING: {discovery_summary['missing_files']} missing files reported.")

    if max_videos_per_class is not None and max_videos_per_class > 0:
        selected_parts: list[pd.DataFrame] = []
        for label_idx in sorted(CLASS_NAMES.keys()):
            class_df = (
                video_df[video_df["label"] == label_idx]
                .sort_values("video_path", kind="mergesort")
                .head(max_videos_per_class)
            )
            selected_parts.append(class_df)
        video_df = pd.concat(selected_parts, ignore_index=True)
    else:
        video_df = video_df.sort_values(["label", "video_path"], kind="mergesort").reset_index(
            drop=True
        )
        if max_videos is not None and max_videos > 0:
            video_df = video_df.head(max_videos).copy()

    class_counts = video_df["label"].value_counts().to_dict() if not video_df.empty else {}
    print(
        "Selected videos for preprocessing: "
        + ", ".join(
            f"{name} ({idx})={int(class_counts.get(idx, 0))}"
            for idx, name in sorted(CLASS_NAMES.items())
        )
    )

    detector = FaceDetector(
        backend=prep_cfg.get("face_detector_backend", "haar"),
        target_size=prep_cfg.get("target_size", 224),
        face_margin=prep_cfg.get("face_margin", 0.20),
        min_face_size=prep_cfg.get("min_face_size", 40),
        max_faces_per_frame=prep_cfg.get("max_faces_per_frame", 5),
        dnn_prototxt=prep_cfg.get("dnn_prototxt"),
        dnn_model=prep_cfg.get("dnn_model"),
    )

    per_class_stats = {
        idx: ClassProcessingStats(
            selected=int((video_df["label"] == idx).sum()) if not video_df.empty else 0
        )
        for idx in sorted(CLASS_NAMES.keys())
    }
    stats = VideoProcessingStats(total_videos=len(video_df), per_class=per_class_stats)

    manifest_rows: list[dict[str, Any]] = []
    completed_video_ids: set[str] = set()
    if resume and manifest_path.exists() and manifest_path.stat().st_size > 0:
        existing_df = pd.read_csv(manifest_path)
        if not existing_df.empty and "video_id" in existing_df.columns:
            existing_df = existing_df.drop_duplicates(subset=["sample_id"], keep="last")
            manifest_rows = existing_df.to_dict(orient="records")
            completed_video_ids = set(existing_df["video_id"].astype(str))
            print(
                f"Resume enabled: found {len(completed_video_ids)} already-processed videos "
                f"({len(manifest_rows)} face crops) in {manifest_path}."
            )

    error_rows: list[dict[str, Any]] = []
    no_face_video_ids: set[str] = set()
    failed_video_ids: set[str] = set()
    if resume and error_log_path.exists() and error_log_path.stat().st_size > 0:
        existing_err_df = pd.read_csv(error_log_path)
        if not existing_err_df.empty and "video_id" in existing_err_df.columns:
            existing_err_df = existing_err_df.drop_duplicates(subset=["video_id"], keep="last")
            error_rows = existing_err_df.to_dict(orient="records")
            for erow in error_rows:
                vid = str(erow["video_id"])
                issue = str(erow.get("issue", ""))
                if issue == "no_faces_detected":
                    no_face_video_ids.add(vid)
                else:
                    failed_video_ids.add(vid)
            print(
                f"Resume enabled: found {len(no_face_video_ids)} no-face and "
                f"{len(failed_video_ids)} failed videos in {error_log_path}."
            )

    videos_since_save = 0
    save_interval = max(1, int(save_every))

    progress = tqdm(video_df.iterrows(), total=len(video_df), desc="Preprocessing videos")
    for _, row in progress:
        video_path = Path(row["video_path"])
        video_id = str(row["video_id"])
        label = int(row["label"])
        label_name = str(row["label_name"])
        cstats = per_class_stats[label]

        if (
            video_id in completed_video_ids
            or video_id in no_face_video_ids
            or video_id in failed_video_ids
        ):
            stats.skipped_resumed += 1
            cstats.skipped_resumed += 1
            continue

        try:
            face_records, info = extract_faces_from_video(
                video_path=video_path,
                face_detector=detector,
                frames_per_video=prep_cfg.get("frames_per_video", 16),
                frame_interval=prep_cfg.get("frame_interval"),
            )
            stats.processed_videos += 1
            stats.total_frames_sampled += info["frames_sampled"]

            if not face_records:
                stats.no_face_videos += 1
                cstats.no_face += 1
                error_rows.append(
                    {
                        "video_id": video_id,
                        "video_path": str(video_path),
                        "label": label,
                        "issue": "no_faces_detected",
                    }
                )
            else:
                video_manifest_rows: list[dict[str, Any]] = []
                for rec in face_records:
                    out_name = (
                        f"{video_id}_f{rec['frame_number']:05d}_face{rec['face_index']}.jpg"
                    )
                    out_path = processed_dir / label_name / out_name
                    crop_bgr = cv2.cvtColor(rec["crop_rgb"], cv2.COLOR_RGB2BGR)
                    ok = cv2.imwrite(str(out_path), crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok:
                        raise IOError(f"Failed to write processed face crop to {out_path}")

                    video_manifest_rows.append(
                        {
                            "sample_id": out_path.stem,
                            "video_id": video_id,
                            "source_video": video_path.as_posix(),
                            "media_type": "video",
                            "frame_number": rec["frame_number"],
                            "timestamp_sec": rec["timestamp_sec"],
                            "face_index": rec["face_index"],
                            "label": label,
                            "label_name": label_name,
                            "processed_image_path": out_path.as_posix(),
                        }
                    )
                # Commit video rows only after every face crop for this video succeeds.
                manifest_rows.extend(video_manifest_rows)
                stats.total_faces_saved += len(video_manifest_rows)
                cstats.faces_saved += len(video_manifest_rows)
                cstats.successful += 1
                completed_video_ids.add(video_id)
        except Exception as exc:
            stats.corrupted_videos += 1
            cstats.failed += 1
            error_rows.append(
                {
                    "video_id": video_id,
                    "video_path": str(video_path),
                    "label": label,
                    "issue": f"corrupted_or_unreadable: {exc}",
                }
            )

        videos_since_save += 1
        if videos_since_save >= save_interval:
            _atomic_write_csv(manifest_rows, manifest_path)
            _atomic_write_csv(error_rows, error_log_path)
            videos_since_save = 0

        progress.set_postfix(
            REAL_ok=per_class_stats[0].successful,
            FAKE_ok=per_class_stats[1].successful,
            fail=stats.corrupted_videos,
            no_face=stats.no_face_videos,
        )

    _atomic_write_csv(manifest_rows, manifest_path)
    _atomic_write_csv(error_rows, error_log_path)

    manifest_df = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    if error_rows:
        print(f"Logged preprocessing issues to {error_log_path}")

    print(
        f"\nPreprocessing Summary:\n"
        f"  Total selected:      {stats.total_videos}\n"
        f"  Skipped (resumed):   {stats.skipped_resumed}\n"
        f"  Newly processed:     {stats.processed_videos}\n"
        f"  Corrupted/failed:    {stats.corrupted_videos}\n"
        f"  No faces detected:   {stats.no_face_videos}\n"
        f"  Frames sampled:      {stats.total_frames_sampled}\n"
        f"  New faces saved:     {stats.total_faces_saved}\n"
        f"  Total manifest rows: {len(manifest_df)}\n"
        f"  Manifest saved to:   {manifest_path}"
    )
    print("\nPer-Class Breakdown:")
    for idx, name in sorted(CLASS_NAMES.items()):
        cs = per_class_stats[idx]
        print(
            f"  {name} ({idx}): selected={cs.selected}, resumed={cs.skipped_resumed}, "
            f"successful={cs.successful}, no_face={cs.no_face}, failed={cs.failed}, "
            f"new_faces={cs.faces_saved}"
        )
    return manifest_df, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess videos and extract face crops.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional limit on total number of videos to process.",
    )
    parser.add_argument(
        "--max-videos-per-class",
        type=int,
        default=None,
        help="Optional deterministic limit on videos per class (e.g. 10 -> 10 REAL + 10 FAKE).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing manifest.csv and reprocess selected videos from scratch.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="Flush manifest and error logs to disk every N newly processed videos.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    preprocess_video_dataset(
        config,
        max_videos=args.max_videos,
        max_videos_per_class=args.max_videos_per_class,
        resume=not args.no_resume,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
