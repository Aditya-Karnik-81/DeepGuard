"""Source-level error analysis across all DeepGuard test videos."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

CLASS_NAMES = {0: "REAL", 1: "FAKE"}


def _validate_columns(df: pd.DataFrame, name: str, required: tuple[str, ...]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def analyze_source_errors(
    test_manifest_csv: str | Path = "datasets/splits/test.csv",
    video_predictions_csv: str | Path = "outputs/video_predictions.csv",
    false_positives_csv: str | Path = "outputs/false_positives.csv",
    false_negatives_csv: str | Path = "outputs/false_negatives.csv",
    output_dir: str | Path = "outputs",
    min_group_videos: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join test manifest source metadata with all video predictions and analyze error rates."""
    test_path = Path(test_manifest_csv)
    preds_path = Path(video_predictions_csv)
    fp_path = Path(false_positives_csv)
    fn_path = Path(false_negatives_csv)

    for p in (test_path, preds_path, fp_path, fn_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    test_df = pd.read_csv(test_path)
    preds_df = pd.read_csv(preds_path)
    fp_df = pd.read_csv(fp_path)
    fn_df = pd.read_csv(fn_path)

    if test_df.empty:
        raise ValueError(f"Test manifest is empty: {test_path}")
    if preds_df.empty:
        raise ValueError(f"Video predictions CSV is empty: {preds_path}")

    _validate_columns(test_df, "test.csv", ("video_id", "source_video", "media_type"))
    _validate_columns(
        preds_df,
        "video_predictions.csv",
        ("video_id", "true_label", "predicted_label", "mean_fake_probability", "num_frames"),
    )
    _validate_columns(fp_df, "false_positives.csv", ("video_id",))
    _validate_columns(fn_df, "false_negatives.csv", ("video_id",))

    # Handle missing source metadata explicitly without inferring from filenames.
    test_meta = test_df[["video_id", "source_video", "media_type"]].copy()
    test_meta["video_id"] = test_meta["video_id"].astype(str)

    missing_source_count = int(test_meta["source_video"].isna().sum())
    missing_media_count = int(test_meta["media_type"].isna().sum())
    if missing_source_count > 0:
        print(f"WARNING: {missing_source_count} row(s) in test.csv have missing source_video.")
        test_meta["source_video"] = test_meta["source_video"].fillna("MISSING_SOURCE")
    if missing_media_count > 0:
        print(f"WARNING: {missing_media_count} row(s) in test.csv have missing media_type.")
        test_meta["media_type"] = test_meta["media_type"].fillna("MISSING_MEDIA_TYPE")

    test_meta["source_video"] = test_meta["source_video"].astype(str)
    test_meta["media_type"] = test_meta["media_type"].astype(str)

    video_meta = test_meta.groupby("video_id", as_index=False, sort=True).agg(
        source_video=("source_video", "first"),
        media_type=("media_type", "first"),
    )

    preds_clean = preds_df.copy()
    preds_clean["video_id"] = preds_clean["video_id"].astype(str)

    merged = preds_clean.merge(video_meta, on="video_id", how="left")
    unmatched = int(merged["source_video"].isna().sum())
    if unmatched > 0:
        print(f"WARNING: {unmatched} video(s) in video_predictions.csv had no match in test.csv.")
        merged["source_video"] = merged["source_video"].fillna("MISSING_SOURCE")
        merged["media_type"] = merged["media_type"].fillna("MISSING_MEDIA_TYPE")

    fp_ids = set(fp_df["video_id"].astype(str))
    fn_ids = set(fn_df["video_id"].astype(str))

    merged["is_fp"] = merged["video_id"].isin(fp_ids) | (
        (merged["true_label"] == 0) & (merged["predicted_label"] == 1)
    )
    merged["is_fn"] = merged["video_id"].isin(fn_ids) | (
        (merged["true_label"] == 1) & (merged["predicted_label"] == 0)
    )
    merged["is_error"] = merged["is_fp"] | merged["is_fn"]

    def _aggregate_groups(df_in: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        grouped = (
            df_in.groupby(group_cols, as_index=False, sort=True)
            .agg(
                num_videos=("video_id", "count"),
                num_incorrect=("is_error", "sum"),
                false_positives=("is_fp", "sum"),
                false_negatives=("is_fn", "sum"),
                avg_mean_fake_probability=("mean_fake_probability", "mean"),
                avg_num_frames=("num_frames", "mean"),
            )
        )
        grouped["error_rate"] = grouped["num_incorrect"] / grouped["num_videos"]
        if "true_label" in grouped.columns:
            grouped["true_label_name"] = grouped["true_label"].map(CLASS_NAMES)
        return grouped

    analysis_df = _aggregate_groups(
        merged, ["source_video", "media_type", "true_label"]
    ).sort_values(["error_rate", "num_videos"], ascending=[False, False], kind="mergesort")

    summary_df = _aggregate_groups(
        merged, ["media_type", "true_label"]
    ).sort_values(["error_rate", "num_videos"], ascending=[False, False], kind="mergesort")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = out_dir / "source_error_analysis.csv"
    summary_path = out_dir / "source_error_summary.csv"

    analysis_df.to_csv(analysis_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"\n=== DeepGuard Source-Level Error Analysis ({len(merged)} test videos) ===")
    print("\nSummary by (media_type, true_label):")
    print(
        summary_df[
            [
                "media_type",
                "true_label_name",
                "num_videos",
                "num_incorrect",
                "false_positives",
                "false_negatives",
                "error_rate",
                "avg_mean_fake_probability",
                "avg_num_frames",
            ]
        ].to_string(index=False)
    )

    eligible_source_groups = analysis_df[analysis_df["num_videos"] >= min_group_videos]
    print(
        f"\nTop 10 (source_video, media_type, true_label) groups with highest error rate "
        f"(min {min_group_videos} videos):"
    )
    if eligible_source_groups.empty:
        print(
            f"  No (source_video, media_type, true_label) group has >= {min_group_videos} videos "
            f"(each source_video path corresponds to fewer than {min_group_videos} videos)."
        )
    else:
        print(
            eligible_source_groups.head(10)[
                [
                    "source_video",
                    "media_type",
                    "true_label_name",
                    "num_videos",
                    "num_incorrect",
                    "error_rate",
                    "avg_mean_fake_probability",
                    "avg_num_frames",
                ]
            ].to_string(index=False)
        )

    print(f"\nSaved full source analysis to: {analysis_path}")
    print(f"Saved group summary to:        {summary_path}")
    return analysis_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze DeepGuard video-level errors grouped by source_video, media_type, and true_label."
    )
    parser.add_argument("--test-manifest", type=str, default="datasets/splits/test.csv")
    parser.add_argument("--video-predictions", type=str, default="outputs/video_predictions.csv")
    parser.add_argument("--false-positives", type=str, default="outputs/false_positives.csv")
    parser.add_argument("--false-negatives", type=str, default="outputs/false_negatives.csv")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--min-group-videos", type=int, default=5)
    args = parser.parse_args()

    analyze_source_errors(
        test_manifest_csv=args.test_manifest,
        video_predictions_csv=args.video_predictions,
        false_positives_csv=args.false_positives,
        false_negatives_csv=args.false_negatives,
        output_dir=args.output_dir,
        min_group_videos=args.min_group_videos,
    )


if __name__ == "__main__":
    main()
