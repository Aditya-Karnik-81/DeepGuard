"""Dataset inspection, validation, and leakage-safe video-level splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import cv2
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from src import CLASS_NAMES, load_config

PATH_COLUMN_CANDIDATES = (
    "video_path",
    "filepath",
    "file_path",
    "path",
    "filename",
    "file_name",
    "file",
    "video",
    "video_name",
    "name",
    "clip_id",
    "id",
)

LABEL_COLUMN_CANDIDATES = (
    "label",
    "class",
    "target",
    "category",
    "type",
    "is_fake",
    "fake",
    "ground_truth",
    "gt",
)


def _normalize_label(raw_value: Any) -> Optional[int]:
    """Normalize heterogeneous label representations to 0 (REAL) or 1 (FAKE)."""
    if pd.isna(raw_value):
        return None
    if isinstance(raw_value, bool):
        return int(raw_value)
    if isinstance(raw_value, (int, float)) and raw_value in (0, 1):
        return int(raw_value)

    text = str(raw_value).strip().lower()
    if text in {"0", "real", "authentic", "genuine", "original", "pristine", "false"}:
        return 0
    if text in {"1", "fake", "deepfake", "manipulated", "synthetic", "forged", "true"}:
        return 1
    return None


def _detect_metadata_columns(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    """Heuristically identify path/filename and label columns in metadata.csv."""
    lower_map = {col.lower().strip(): col for col in df.columns}
    path_col = next((lower_map[c] for c in PATH_COLUMN_CANDIDATES if c in lower_map), None)
    label_col = next((lower_map[c] for c in LABEL_COLUMN_CANDIDATES if c in lower_map), None)
    return path_col, label_col


def _resolve_video_roots(config: dict[str, Any]) -> tuple[Path, Path, Optional[Path]]:
    """Locate Real-vid, Fake-vid, and metadata.csv under raw_dir (with root fallback)."""
    paths_cfg = config["paths"]
    raw_dir = Path(paths_cfg["raw_dir"])
    real_dir = raw_dir / paths_cfg.get("real_vid_subdir", "Real-vid")
    fake_dir = raw_dir / paths_cfg.get("fake_vid_subdir", "Fake-vid")
    metadata_path = raw_dir / paths_cfg.get("metadata_filename", "metadata.csv")

    if not real_dir.exists() and Path("Real-vid").exists():
        print("NOTE: datasets/raw/Real-vid not found; falling back to ./Real-vid")
        real_dir = Path("Real-vid")
    if not fake_dir.exists() and Path("Fake-vid").exists():
        print("NOTE: datasets/raw/Fake-vid not found; falling back to ./Fake-vid")
        fake_dir = Path("Fake-vid")
    if not metadata_path.exists() and Path("metadata.csv").exists():
        metadata_path = Path("metadata.csv")

    return real_dir, fake_dir, metadata_path if metadata_path.exists() else None


def _scan_videos_in_dir(directory: Path, extensions: set[str]) -> list[Path]:
    """Recursively collect video files matching supported extensions."""
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )


def _is_video_readable(video_path: Path) -> bool:
    """Check whether OpenCV can open the video and decode at least one frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False
    ret, frame = cap.read()
    cap.release()
    return bool(ret and frame is not None)


def discover_raw_videos(
    config: dict[str, Any],
    validate_videos: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect raw video directories and optional metadata.csv, returning a clean table."""
    prep_cfg = config["preprocessing"]
    extensions = {ext.lower() for ext in prep_cfg.get("supported_video_extensions", [".mp4", ".mov"])}

    real_dir, fake_dir, metadata_path = _resolve_video_roots(config)
    real_files = _scan_videos_in_dir(real_dir, extensions)
    fake_files = _scan_videos_in_dir(fake_dir, extensions)

    records: list[dict[str, Any]] = []
    for path in real_files:
        records.append(
            {
                "video_id": f"real_{path.stem}",
                "filename": path.name,
                "video_path": path.as_posix(),
                "label": 0,
                "label_name": CLASS_NAMES[0],
                "source": "Real-vid",
            }
        )
    for path in fake_files:
        records.append(
            {
                "video_id": f"fake_{path.stem}",
                "filename": path.name,
                "video_path": path.as_posix(),
                "label": 1,
                "label_name": CLASS_NAMES[1],
                "source": "Fake-vid",
            }
        )

    df = pd.DataFrame(records)
    summary: dict[str, Any] = {
        "real_dir": str(real_dir),
        "fake_dir": str(fake_dir),
        "metadata_path": str(metadata_path) if metadata_path else None,
        "real_videos_found": len(real_files),
        "fake_videos_found": len(fake_files),
        "duplicate_entries": 0,
        "missing_files": 0,
        "label_mismatches": 0,
        "unreadable_videos": 0,
    }

    if not df.empty:
        dup_mask = df.duplicated(subset=["video_path"], keep="first")
        summary["duplicate_entries"] = int(dup_mask.sum())
        if summary["duplicate_entries"] > 0:
            df = df.loc[~dup_mask].reset_index(drop=True)

    # Validate against metadata.csv if present.
    if metadata_path is not None:
        meta_df = pd.read_csv(metadata_path)
        summary["metadata_columns"] = list(meta_df.columns)
        summary["metadata_rows"] = len(meta_df)
        path_col, label_col = _detect_metadata_columns(meta_df)
        summary["detected_path_column"] = path_col
        summary["detected_label_column"] = label_col

        if path_col is None:
            print(
                f"WARNING: Could not infer filename/path column in {metadata_path}. "
                f"Columns found: {list(meta_df.columns)}"
            )
        else:
            meta_dups = int(meta_df.duplicated(subset=[path_col]).sum())
            summary["metadata_duplicates"] = meta_dups

            disk_by_name = {p.name: p for p in real_files + fake_files}
            disk_label_by_name = {p.name: 0 for p in real_files}
            disk_label_by_name.update({p.name: 1 for p in fake_files})

            missing_list: list[str] = []
            mismatch_list: list[str] = []
            for _, mrow in meta_df.iterrows():
                raw_entry = str(mrow[path_col]).strip()
                fname = Path(raw_entry).name
                if fname not in disk_by_name:
                    missing_list.append(raw_entry)
                    continue
                if label_col is not None:
                    norm_lbl = _normalize_label(mrow[label_col])
                    if norm_lbl is not None and norm_lbl != disk_label_by_name[fname]:
                        mismatch_list.append(fname)

            summary["missing_files"] = len(missing_list)
            summary["label_mismatches"] = len(mismatch_list)
            if missing_list:
                print(
                    f"WARNING: {len(missing_list)} entries in metadata.csv are missing on disk "
                    f"(sample: {missing_list[:5]})."
                )
            if mismatch_list:
                print(
                    f"WARNING: {len(mismatch_list)} label mismatches between metadata.csv and "
                    f"folder structure (sample: {mismatch_list[:5]})."
                )
    else:
        print(
            "NOTE: metadata.csv not found. Using folder structure "
            "(Real-vid -> 0 REAL, Fake-vid -> 1 FAKE)."
        )

    if validate_videos and not df.empty:
        readable_flags: list[bool] = []
        unreadable_paths: list[str] = []
        for vpath in tqdm(df["video_path"], desc="Validating video readability"):
            ok = _is_video_readable(Path(vpath))
            readable_flags.append(ok)
            if not ok:
                unreadable_paths.append(vpath)
        summary["unreadable_videos"] = len(unreadable_paths)
        df["is_readable"] = readable_flags
        if unreadable_paths:
            print(
                f"WARNING: Found {len(unreadable_paths)} unreadable/corrupted videos "
                f"(sample: {unreadable_paths[:5]})."
            )

    return df, summary


def create_leakage_safe_splits(
    config: dict[str, Any],
    extra_image_manifest: Optional[Path] = None,
) -> dict[str, pd.DataFrame]:
    """Split processed samples by original video_id into train/val/test CSVs."""
    paths_cfg = config["paths"]
    split_cfg = config["splitting"]

    manifest_path = Path(paths_cfg["processed_manifest"])
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Processed manifest not found at {manifest_path}. "
            "Run video preprocessing first."
        )

    df = pd.read_csv(manifest_path)
    if extra_image_manifest is not None and extra_image_manifest.exists():
        img_df = pd.read_csv(extra_image_manifest)
        df = pd.concat([df, img_df], ignore_index=True)

    required_cols = {"video_id", "label", "processed_image_path"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Processed manifest missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Processed manifest is empty; cannot create splits.")

    train_ratio = float(split_cfg.get("train_ratio", 0.70))
    val_ratio = float(split_cfg.get("val_ratio", 0.15))
    test_ratio = float(split_cfg.get("test_ratio", 0.15))
    seed = int(split_cfg.get("seed", 42))

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    if df["video_id"].isna().any():
        raise ValueError("Processed manifest contains missing video_id values.")
    if "sample_id" in df.columns and df["sample_id"].duplicated().any():
        dup_count = int(df["sample_id"].duplicated().sum())
        raise ValueError(f"Processed manifest contains {dup_count} duplicate sample_id entries.")

    label_consistency = df.groupby("video_id")["label"].nunique()
    inconsistent = label_consistency[label_consistency > 1]
    if not inconsistent.empty:
        raise ValueError(
            f"Found {len(inconsistent)} video_id(s) with conflicting labels: "
            f"{list(inconsistent.index[:5])}"
        )

    # Group deterministically by original video_id to guarantee zero frame leakage across splits.
    video_groups = (
        df.groupby("video_id", as_index=False, sort=True)["label"]
        .agg(lambda s: int(s.iloc[0]))
        .sort_values("video_id", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(video_groups) < 3:
        raise ValueError(
            f"Need at least 3 unique videos/sources to split into train/val/test; "
            f"found {len(video_groups)}."
        )

    splitter1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
    )
    train_idx, temp_idx = next(
        splitter1.split(video_groups["video_id"], video_groups["label"])
    )
    train_videos = set(video_groups.iloc[train_idx]["video_id"])
    temp_df = video_groups.iloc[temp_idx].reset_index(drop=True)

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    splitter2 = StratifiedShuffleSplit(
        n_splits=1, test_size=relative_test_ratio, random_state=seed
    )
    val_idx, test_idx = next(splitter2.split(temp_df["video_id"], temp_df["label"]))
    val_videos = set(temp_df.iloc[val_idx]["video_id"])
    test_videos = set(temp_df.iloc[test_idx]["video_id"])

    splits = {
        "train": df[df["video_id"].isin(train_videos)].reset_index(drop=True),
        "val": df[df["video_id"].isin(val_videos)].reset_index(drop=True),
        "test": df[df["video_id"].isin(test_videos)].reset_index(drop=True),
    }

    # Explicit leakage and completeness checks (always enforced, even with python -O).
    split_video_sets = {name: set(sdf["video_id"]) for name, sdf in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_video_sets[a] & split_video_sets[b]
        if overlap:
            raise RuntimeError(
                f"Data leakage detected between {a} and {b}: {len(overlap)} shared video_id(s) "
                f"(sample: {sorted(overlap)[:5]})"
            )

    total_split_rows = sum(len(sdf) for sdf in splits.values())
    if total_split_rows != len(df):
        raise RuntimeError(
            f"Split row count mismatch: expected {len(df)} total face crops, got {total_split_rows}."
        )

    splits_dir = Path(paths_cfg["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"seed": seed, "splits": {}}
    for split_name, split_df in splits.items():
        out_csv = splits_dir / f"{split_name}.csv"
        split_df.to_csv(out_csv, index=False)
        frame_counts = split_df["label"].value_counts().to_dict()
        vid_counts = (
            split_df.drop_duplicates(subset=["video_id"])["label"].value_counts().to_dict()
        )
        summary["splits"][split_name] = {
            "num_frames": len(split_df),
            "num_videos": int(split_df["video_id"].nunique()),
            "real_videos": int(vid_counts.get(0, 0)),
            "fake_videos": int(vid_counts.get(1, 0)),
            "real_frames": int(frame_counts.get(0, 0)),
            "fake_frames": int(frame_counts.get(1, 0)),
            "csv_path": out_csv.as_posix(),
        }

    with (splits_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nLeakage-Safe Split Summary:")
    for split_name, info in summary["splits"].items():
        print(
            f"  {split_name.upper():5s}: "
            f"{info['num_videos']} videos (REAL={info['real_videos']}, FAKE={info['fake_videos']}) | "
            f"{info['num_frames']} face crops (REAL={info['real_frames']}, FAKE={info['fake_frames']})"
        )
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw dataset or build leakage-safe splits.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["inspect", "split"],
        required=True,
        help="'inspect' validates raw videos/metadata; 'split' creates train/val/test CSVs.",
    )
    parser.add_argument(
        "--validate-videos",
        action="store_true",
        help="In inspect mode, open every video with OpenCV to check readability.",
    )
    parser.add_argument(
        "--extra-image-manifest",
        type=str,
        default=None,
        help="Optional CSV manifest of standalone REAL/FAKE images to include in splits.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.mode == "inspect":
        df, summary = discover_raw_videos(config, validate_videos=args.validate_videos)
        print("\nDataset Inspection Summary:")
        print(json.dumps(summary, indent=2))
        print(f"Total indexed videos: {len(df)}")
    elif args.mode == "split":
        extra = Path(args.extra_image_manifest) if args.extra_image_manifest else None
        create_leakage_safe_splits(config, extra_image_manifest=extra)


if __name__ == "__main__":
    main()
