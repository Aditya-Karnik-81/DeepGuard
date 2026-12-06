"""Generate visual contact sheets for false negative and false positive videos."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

CLASS_NAMES = {0: "REAL", 1: "FAKE"}


def _select_diverse_confident_videos(
    error_df: pd.DataFrame,
    is_false_negative: bool,
    max_videos: int = 12,
) -> pd.DataFrame:
    """Select up to `max_videos`, prioritizing confidence while covering varied frame counts."""
    if error_df.empty:
        return error_df

    ordered = error_df.sort_values(
        by="mean_fake_probability",
        ascending=is_false_negative,
        kind="mergesort",
    ).reset_index(drop=True)

    if len(ordered) <= max_videos:
        return ordered

    selected_indices: list[int] = []
    seen_frame_counts: set[int] = set()

    # First pass: take the top 6 most confident errors regardless of frame count.
    for idx in range(min(6, len(ordered))):
        selected_indices.append(idx)
        seen_frame_counts.add(int(ordered.loc[idx, "num_frames"]))

    # Second pass: add the most confident video for each unseen frame count.
    for idx in range(len(ordered)):
        if len(selected_indices) >= max_videos:
            break
        if idx in selected_indices:
            continue
        nf = int(ordered.loc[idx, "num_frames"])
        if nf not in seen_frame_counts:
            selected_indices.append(idx)
            seen_frame_counts.add(nf)

    # Third pass: fill any remaining slots with the next most confident errors.
    for idx in range(len(ordered)):
        if len(selected_indices) >= max_videos:
            break
        if idx not in selected_indices:
            selected_indices.append(idx)

    return ordered.iloc[selected_indices].reset_index(drop=True)


def _select_representative_crops(
    video_crops_df: pd.DataFrame, max_crops: int = 4
) -> pd.DataFrame:
    """Pick up to `max_crops` evenly distributed across available frames."""
    if video_crops_df.empty:
        return video_crops_df

    sort_cols = [c for c in ("frame_number", "face_index", "sample_id") if c in video_crops_df.columns]
    if sort_cols:
        sorted_df = video_crops_df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        sorted_df = video_crops_df.reset_index(drop=True)

    if len(sorted_df) <= max_crops:
        return sorted_df

    indices = np.linspace(0, len(sorted_df) - 1, num=max_crops, dtype=int).tolist()
    return sorted_df.iloc[indices].reset_index(drop=True)


def _make_placeholder_tile(thumb_size: int, message: str) -> np.ndarray:
    """Create a labeled placeholder tile when an image file is missing or unreadable."""
    tile = np.full((thumb_size, thumb_size, 3), 45, dtype=np.uint8)
    cv2.rectangle(tile, (2, 2), (thumb_size - 3, thumb_size - 3), (90, 90, 200), 2)
    cv2.putText(
        tile,
        message,
        (12, thumb_size // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def _build_contact_sheet(
    selected_df: pd.DataFrame,
    test_df: pd.DataFrame,
    title: str,
    output_path: Path,
    max_crops_per_video: int = 4,
    thumb_size: int = 160,
) -> dict[str, int]:
    """Render and save a readable JPG contact sheet for a set of error videos."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header_h = 56
    meta_w = 340
    pad = 12
    row_h = thumb_size + 2 * pad
    sep_h = 4
    total_w = meta_w + max_crops_per_video * (thumb_size + pad) + pad

    if selected_df.empty:
        canvas = np.full((header_h + 100, total_w, 3), 245, dtype=np.uint8)
        cv2.putText(
            canvas, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            "No error videos found in this category.",
            (16, header_h + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {"videos": 0, "missing_manifest": 0, "missing_images": 0}

    total_h = header_h + len(selected_df) * (row_h + sep_h)
    canvas = np.full((total_h, total_w, 3), 245, dtype=np.uint8)

    # Top title banner.
    cv2.rectangle(canvas, (0, 0), (total_w, header_h), (32, 38, 48), -1)
    cv2.putText(
        canvas,
        title,
        (16, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    stats = {"videos": len(selected_df), "missing_manifest": 0, "missing_images": 0}

    for row_idx, row in selected_df.iterrows():
        y0 = header_h + row_idx * (row_h + sep_h)
        y1 = y0 + row_h
        bg_color = (255, 255, 255) if row_idx % 2 == 0 else (238, 241, 245)
        cv2.rectangle(canvas, (0, y0), (total_w, y1), bg_color, -1)
        cv2.rectangle(canvas, (0, y1), (total_w, y1 + sep_h), (190, 195, 205), -1)

        vid = str(row["video_id"])
        true_lbl = CLASS_NAMES.get(int(row["true_label"]), str(row["true_label"]))
        pred_lbl = CLASS_NAMES.get(int(row["predicted_label"]), str(row["predicted_label"]))
        mean_prob = float(row["mean_fake_probability"])
        num_frames = int(row["num_frames"])

        text_lines = [
            f"Video: {vid}",
            f"True: {true_lbl}  |  Pred: {pred_lbl}",
            f"Mean FAKE Prob: {mean_prob:.4f}",
            f"Frames in test.csv: {num_frames}",
        ]
        for line_i, txt in enumerate(text_lines):
            ty = y0 + 36 + line_i * 32
            weight = 2 if line_i == 0 else 1
            color = (20, 20, 20) if line_i != 2 else (175, 35, 35)
            cv2.putText(
                canvas,
                txt,
                (16, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                color,
                weight,
                cv2.LINE_AA,
            )

        matched_crops = test_df[test_df["video_id"].astype(str) == vid]
        if matched_crops.empty:
            stats["missing_manifest"] += 1
            print(f"WARNING: video_id '{vid}' has no matching face crops in test.csv.")
            tile = _make_placeholder_tile(thumb_size, "NO MANIFEST")
            x0 = meta_w + pad
            canvas[y0 + pad : y0 + pad + thumb_size, x0 : x0 + thumb_size] = tile
            continue

        rep_crops = _select_representative_crops(matched_crops, max_crops=max_crops_per_video)
        for crop_i, crop_row in rep_crops.iterrows():
            x0 = meta_w + pad + crop_i * (thumb_size + pad)
            img_path = Path(str(crop_row["processed_image_path"]))
            if not img_path.is_file():
                stats["missing_images"] += 1
                print(f"WARNING: Missing crop image for {vid}: {img_path}")
                tile = _make_placeholder_tile(thumb_size, "MISSING IMG")
            else:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    stats["missing_images"] += 1
                    print(f"WARNING: Unreadable crop image for {vid}: {img_path}")
                    tile = _make_placeholder_tile(thumb_size, "BAD IMAGE")
                else:
                    tile = cv2.resize(img_bgr, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
                    if "frame_number" in crop_row and not pd.isna(crop_row["frame_number"]):
                        frame_lbl = f"f{int(crop_row['frame_number'])}"
                        cv2.rectangle(tile, (0, 0), (58, 22), (0, 0, 0), -1)
                        cv2.putText(
                            tile,
                            frame_lbl,
                            (4, 16),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

            canvas[y0 + pad : y0 + pad + thumb_size, x0 : x0 + thumb_size] = tile

    ok = cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError(f"Failed to write contact sheet to {output_path}")
    return stats


def generate_error_contact_sheets(
    false_negatives_csv: str | Path = "outputs/false_negatives.csv",
    false_positives_csv: str | Path = "outputs/false_positives.csv",
    test_manifest_csv: str | Path = "datasets/splits/test.csv",
    output_dir: str | Path = "outputs/error_inspection",
    max_videos_per_group: int = 12,
    max_crops_per_video: int = 4,
) -> None:
    """Load error CSVs and test.csv and render FN/FP visual contact sheets."""
    fn_path = Path(false_negatives_csv)
    fp_path = Path(false_positives_csv)
    test_path = Path(test_manifest_csv)

    for p in (fn_path, fp_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    fn_df = pd.read_csv(fn_path)
    fp_df = pd.read_csv(fp_path)
    test_df = pd.read_csv(test_path)

    for col in ("video_id", "processed_image_path"):
        if col not in test_df.columns:
            raise ValueError(f"Test manifest {test_path} missing required column '{col}'.")

    selected_fn = _select_diverse_confident_videos(
        fn_df, is_false_negative=True, max_videos=max_videos_per_group
    )
    selected_fp = _select_diverse_confident_videos(
        fp_df, is_false_negative=False, max_videos=max_videos_per_group
    )

    out_dir = Path(output_dir)
    fn_out = out_dir / "false_negative_contact_sheet.jpg"
    fp_out = out_dir / "false_positive_contact_sheet.jpg"

    fn_stats = _build_contact_sheet(
        selected_fn,
        test_df,
        title="DeepGuard Error Inspection: False Negatives (Actual FAKE, Predicted REAL)",
        output_path=fn_out,
        max_crops_per_video=max_crops_per_video,
    )
    fp_stats = _build_contact_sheet(
        selected_fp,
        test_df,
        title="DeepGuard Error Inspection: False Positives (Actual REAL, Predicted FAKE)",
        output_path=fp_out,
        max_crops_per_video=max_crops_per_video,
    )

    print(
        f"\nContact Sheets Generated:\n"
        f"  False Negatives: {fn_out} "
        f"(videos={fn_stats['videos']}, missing_manifest={fn_stats['missing_manifest']}, "
        f"missing_images={fn_stats['missing_images']})\n"
        f"  False Positives: {fp_out} "
        f"(videos={fp_stats['videos']}, missing_manifest={fp_stats['missing_manifest']}, "
        f"missing_images={fp_stats['missing_images']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate visual inspection contact sheets for DeepGuard errors."
    )
    parser.add_argument("--false-negatives", type=str, default="outputs/false_negatives.csv")
    parser.add_argument("--false-positives", type=str, default="outputs/false_positives.csv")
    parser.add_argument("--test-manifest", type=str, default="datasets/splits/test.csv")
    parser.add_argument("--output-dir", type=str, default="outputs/error_inspection")
    parser.add_argument("--max-videos", type=int, default=12)
    parser.add_argument("--max-crops", type=int, default=4)
    args = parser.parse_args()

    generate_error_contact_sheets(
        false_negatives_csv=args.false_negatives,
        false_positives_csv=args.false_positives,
        test_manifest_csv=args.test_manifest,
        output_dir=args.output_dir,
        max_videos_per_group=args.max_videos,
        max_crops_per_video=args.max_crops,
    )


if __name__ == "__main__":
    main()
