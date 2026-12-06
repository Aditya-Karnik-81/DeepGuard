"""DeepGuard — Streamlit Video Deepfake Detection Application."""

from __future__ import annotations

import copy
import html
import logging
from pathlib import Path
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

if TYPE_CHECKING:
    from src.inference.video_predictor import VideoPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import load_config

logger = logging.getLogger(__name__)
EXPERIMENT_B_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "experiment_b" / "best_model.pt"
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
SUPPORTED_EXTENSIONS = (".mp4", ".avi", ".mov")
MAX_UPLOAD_MB = 200
DECISION_THRESHOLD = 0.45


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b0e14;
            color: #e5e7eb;
        }
        .dg-card {
            background-color: #121722;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .dg-metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .dg-metric-value {
            font-size: 1.55rem;
            font-weight: 600;
            color: #f8fafc;
        }
        .dg-badge-real {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            background-color: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #34d399;
            font-weight: 600;
            letter-spacing: 0.05em;
        }
        .dg-badge-fake {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            background-color: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.45);
            color: #f87171;
            font-weight: 600;
            letter-spacing: 0.05em;
        }
        .dg-pipeline-step {
            background-color: #121722;
            border: 1px solid #1e293b;
            border-left: 3px solid #3b82f6;
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.45rem;
            font-size: 0.92rem;
        }
        .dg-muted {
            color: #94a3b8;
            font-size: 0.88rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading DeepGuard Experiment B model...")
def get_video_predictor() -> VideoPredictor:
    """Load the Experiment B checkpoint once and reuse it across requests."""
    if not EXPERIMENT_B_CHECKPOINT.exists():
        raise FileNotFoundError(
            "Experiment B model checkpoint was not found. "
            "Ensure checkpoints/experiment_b/best_model.pt is present locally."
        )
    from src.inference.video_predictor import VideoPredictor

    base_cfg = load_config(CONFIG_PATH)
    gui_cfg = copy.deepcopy(base_cfg)
    gui_cfg["preprocessing"]["supported_video_extensions"] = list(SUPPORTED_EXTENSIONS)
    gui_cfg["inference"]["video_fake_threshold"] = DECISION_THRESHOLD
    gui_cfg["inference"]["min_faces_for_summary"] = 1
    return VideoPredictor(checkpoint_path=EXPERIMENT_B_CHECKPOINT, config=gui_cfg)


def _render_header() -> None:
    st.markdown(
        """
        <div style="padding-bottom: 0.75rem; border-bottom: 1px solid #1e293b; margin-bottom: 1.5rem;">
            <div style="font-size: 0.8rem; color: #60a5fa; letter-spacing: 0.1em; text-transform: uppercase;">
                Video Forensics Research System
            </div>
            <h1 style="margin: 0.15rem 0 0.25rem 0; font-size: 2.05rem; color: #f8fafc;">
                DeepGuard
            </h1>
            <div class="dg-muted">AI-Powered Video Deepfake Detection &mdash; EfficientNet-B0 (Experiment B)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_home() -> None:
    st.subheader("Overview")
    st.markdown(
        """
        <div class="dg-card">
            <p style="margin-bottom: 0.6rem;">
                <strong>DeepGuard</strong> is a deep learning video classification system built to analyze
                facial content in uploaded videos and estimate whether the visual stream is
                <strong>REAL</strong> or <strong>FAKE</strong>.
            </p>
            <p class="dg-muted" style="margin-bottom: 0;">
                The system samples frames at uniform intervals, detects and crops faces to 224&times;224 RGB,
                evaluates each face crop with a partially fine-tuned <strong>EfficientNet-B0</strong> backbone,
                aggregates frame-level probabilities by mean FAKE score, and classifies at threshold
                <strong>0.45</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Experiment B — Held-Out Video-Level Test Metrics")
    st.caption(
        "Evaluated on 1,295 held-out test videos (21,083 face crops) at validation-selected threshold 0.45. "
        "These benchmark results reflect the HiDF test split and are not a guarantee of performance on every uploaded video."
    )

    metrics = [
        ("Accuracy", "90.19%"),
        ("Precision", "90.62%"),
        ("Recall", "89.64%"),
        ("F1-Score", "90.13%"),
        ("ROC-AUC", "96.23%"),
    ]
    cols = st.columns(5)
    for col, (label, val) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="dg-card">
                    <div class="dg-metric-label">{label}</div>
                    <div class="dg-metric-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(
            """
            <div class="dg-card">
                <h4 style="margin-top: 0; color: #f8fafc;">Model &amp; Training Summary</h4>
                <ul style="color: #cbd5e1; padding-left: 1.1rem; margin-bottom: 0;">
                    <li><strong>Backbone:</strong> EfficientNet-B0 (ImageNet pretrained)</li>
                    <li><strong>Fine-Tuning:</strong> Final 2 feature blocks + classifier head (1,131,954 trainable params)</li>
                    <li><strong>Dataset:</strong> HiDF (8,633 processed videos; 139,581 face crops)</li>
                    <li><strong>Split Strategy:</strong> Leakage-safe 70/15/15 split by <code>video_id</code></li>
                    <li><strong>Aggregation:</strong> Mean FAKE probability across detected faces</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            """
            <div class="dg-card">
                <h4 style="margin-top: 0; color: #f8fafc;">Detection Pipeline</h4>
                <div class="dg-pipeline-step">1. Validate &amp; sample frames from uploaded video</div>
                <div class="dg-pipeline-step">2. Detect faces &amp; extract 224&times;224 RGB crops</div>
                <div class="dg-pipeline-step">3. Run EfficientNet-B0 inference per face crop</div>
                <div class="dg-pipeline-step">4. Aggregate via mean FAKE probability &amp; apply 0.45 threshold</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_probability_bar(mean_fake_prob: float, threshold: float) -> None:
    pct = max(0.0, min(100.0, mean_fake_prob * 100.0))
    thresh_pct = threshold * 100.0
    bar_color = "#ef4444" if mean_fake_prob >= threshold else "#10b981"
    st.markdown(
        f"""
        <div class="dg-card">
            <div style="display: flex; justify-content: space-between; margin-bottom: 0.45rem;">
                <span class="dg-metric-label" style="margin-bottom: 0;">Mean FAKE Probability Score</span>
                <span style="font-weight: 600; color: #f8fafc;">{pct:.2f}% (Threshold: {thresh_pct:.0f}%)</span>
            </div>
            <div style="position: relative; width: 100%; height: 14px; background-color: #1e293b; border-radius: 999px; overflow: hidden;">
                <div style="width: {pct:.2f}%; height: 100%; background-color: {bar_color}; border-radius: 999px;"></div>
            </div>
            <div style="display: flex; justify-content: space-between; margin-top: 0.35rem; font-size: 0.78rem; color: #94a3b8;">
                <span>0% (REAL)</span>
                <span>Threshold: {threshold:.2f}</span>
                <span>100% (FAKE)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_video_detection() -> None:
    st.subheader("Video Deepfake Detection")
    st.markdown(
        f"<p class='dg-muted'>Upload a video ({', '.join(ext.upper().lstrip('.') for ext in SUPPORTED_EXTENSIONS)}) "
        f"up to {MAX_UPLOAD_MB} MB. Uploaded videos are processed temporarily in memory/temp storage and deleted immediately after analysis.</p>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Select a video file",
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        st.info("Upload an MP4, AVI, or MOV video to begin analysis.")
        return

    file_ext = Path(uploaded_file.name).suffix.lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        st.error(f"Unsupported file format '{file_ext}'. Please upload an MP4, AVI, or MOV video.")
        return

    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_UPLOAD_MB:
        st.error(f"Uploaded file ({file_size_mb:.1f} MB) exceeds the {MAX_UPLOAD_MB} MB limit.")
        return

    if uploaded_file.size == 0:
        st.error("The uploaded file is empty (0 bytes).")
        return

    col_preview, col_meta = st.columns([3, 2])
    with col_preview:
        st.video(uploaded_file)
    with col_meta:
        st.markdown(
            f"""
            <div class="dg-card">
                <div class="dg-metric-label">Uploaded File</div>
                <div style="font-weight: 600; color: #f8fafc; word-break: break-word;">{html.escape(uploaded_file.name)}</div>
                <div class="dg-muted" style="margin-top: 0.4rem;">
                    Format: {file_ext.upper().lstrip('.')} &bull; Size: {file_size_mb:.2f} MB
                </div>
                <div class="dg-muted" style="margin-top: 0.4rem;">
                    Decision Rule: Mean FAKE Prob &ge; {DECISION_THRESHOLD:.2f} &rarr; FAKE
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        analyze_clicked = st.button("Analyze Video", type="primary", width="stretch")

    if not analyze_clicked:
        return

    try:
        predictor = get_video_predictor()
    except FileNotFoundError as exc:
        logger.exception("DeepGuard checkpoint is unavailable")
        st.error(f"Model configuration error: {exc}")
        return
    except Exception:
        logger.exception("Could not initialize the Experiment B video model")
        st.error(
            "The Experiment B model could not be initialized. Verify the checkpoint and "
            "PyTorch runtime, including any system restrictions on native libraries."
        )
        return

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = Path(tmp_file.name)

        start_time = time.perf_counter()
        with st.status("Running DeepGuard video analysis...", expanded=True) as status_box:
            st.write("Sampling frames and detecting faces...")
            result: dict[str, Any] = predictor.predict(tmp_path)
            elapsed_sec = time.perf_counter() - start_time
            status_box.update(label=f"Analysis completed in {elapsed_sec:.2f}s", state="complete")

        summary = result["video_summary"]
        if summary["status"] == "NO_FACES_DETECTED":
            st.warning(
                f"No faces were detected across {result['num_frames_sampled']} sampled frames. "
                "DeepGuard requires visible facial content to make a classification."
            )
            return

        mean_fake = float(summary["mean_fake_probability"])
        predicted_label = "FAKE" if mean_fake >= DECISION_THRESHOLD else "REAL"
        badge_cls = "dg-badge-fake" if predicted_label == "FAKE" else "dg-badge-real"

        st.markdown("---")
        st.subheader("Analysis Results")

        st.markdown(
            f"""
            <div class="dg-card" style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <div class="dg-metric-label">Final Video Classification</div>
                    <div style="font-size: 1.1rem; color: #cbd5e1; margin-top: 0.25rem;">
                        Aggregated across {result['num_faces_analyzed']} detected face(s) in
                        {result['num_frames_with_faces']} frame(s)
                    </div>
                </div>
                <span class="{badge_cls}">{predicted_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_cols = st.columns(5)
        card_items = [
            ("Mean FAKE Prob", f"{mean_fake:.4f}"),
            ("Threshold", f"{DECISION_THRESHOLD:.2f}"),
            ("Frames Sampled", str(result["num_frames_sampled"])),
            ("Faces Analyzed", str(result["num_faces_analyzed"])),
            ("Duration", f"{elapsed_sec:.2f}s"),
        ]
        for col, (lbl, val) in zip(m_cols, card_items):
            with col:
                st.markdown(
                    f"""
                    <div class="dg-card">
                        <div class="dg-metric-label">{lbl}</div>
                        <div class="dg-metric-value" style="font-size: 1.3rem;">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        _render_probability_bar(mean_fake, DECISION_THRESHOLD)

        if predicted_label == "FAKE":
            explanation = (
                f"The mean FAKE probability across all {result['num_faces_analyzed']} detected face crop(s) "
                f"is {mean_fake:.4f}, which meets or exceeds the {DECISION_THRESHOLD:.2f} decision threshold."
            )
        else:
            explanation = (
                f"The mean FAKE probability across all {result['num_faces_analyzed']} detected face crop(s) "
                f"is {mean_fake:.4f}, which is below the {DECISION_THRESHOLD:.2f} decision threshold."
            )

        st.info(
            f"{explanation}\n\n"
            "Note: The displayed fake probability is an uncalibrated model score from a research classifier, "
            "not a guarantee or definitive proof of media authenticity."
        )

        frame_preds = result.get("frame_predictions", [])
        if frame_preds:
            with st.expander("Frame-Level Face Predictions"):
                frame_df = pd.DataFrame(
                    [
                        {
                            "Frame": item["frame_number"],
                            "Timestamp (s)": item["timestamp_sec"],
                            "Face #": item["face_index"],
                            "FAKE Prob": item["fake_probability"],
                            "REAL Prob": item["real_probability"],
                        }
                        for item in frame_preds
                    ]
                )
                st.line_chart(frame_df.set_index("Timestamp (s)")["FAKE Prob"])
                st.dataframe(frame_df, width="stretch", hide_index=True)

    except (IOError, ValueError):
        logger.exception("Could not process the uploaded video")
        st.error(
            "Could not process this video. Verify that it is a supported, readable video and try again."
        )
    except Exception:
        logger.exception("Unexpected error while analyzing an uploaded video")
        st.error(
            "An unexpected error occurred while analyzing the video. "
            "Details were recorded in the server log."
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                logger.exception("Could not remove temporary uploaded video")
                st.warning(
                    "The temporary uploaded video could not be removed automatically. "
                    "Please remove it from the temporary directory."
                )


def _render_about() -> None:
    st.subheader("About DeepGuard & Model Architecture")
    st.markdown(
        """
        <div class="dg-card">
            <h4 style="margin-top: 0; color: #f8fafc;">What Are Deepfakes &amp; Why Detection Matters</h4>
            <p style="color: #cbd5e1; margin-bottom: 0;">
                Deepfakes are synthetic or manipulated media in which a person's facial identity, expression,
                or lip movements are altered using deep generative models. Automated detection supports
                media verification research, digital forensics, and misinformation mitigation.
            </p>
        </div>

        <div class="dg-card">
            <h4 style="margin-top: 0; color: #f8fafc;">EfficientNet-B0, Transfer Learning &amp; Fine-Tuning</h4>
            <p style="color: #cbd5e1;">
                DeepGuard uses <strong>EfficientNet-B0</strong> pretrained on ImageNet with a 2-class linear
                classification head (<code>0 = REAL</code>, <code>1 = FAKE</code>):
            </p>
            <ul style="color: #cbd5e1; padding-left: 1.1rem; margin-bottom: 0;">
                <li><strong>Experiment A (Baseline Transfer Learning):</strong> Froze the feature extractor and trained only the 2,562-parameter classification head (77.30% test accuracy, 84.49% ROC-AUC).</li>
                <li><strong>Experiment B (Partial Fine-Tuning):</strong> Unfroze the final two EfficientNet feature blocks alongside the classifier (1,131,954 trainable parameters) using differential learning rates (1e-5 backbone, 1e-4 head), improving held-out video-level test accuracy to <strong>90.19%</strong> and ROC-AUC to <strong>96.23%</strong>.</li>
            </ul>
        </div>

        <div class="dg-card">
            <h4 style="margin-top: 0; color: #f8fafc;">Processing Pipeline</h4>
            <p style="color: #60a5fa; font-weight: 500; margin-bottom: 0.4rem;">
                Video Upload &rarr; Face Detection &rarr; Face Cropping (224&times;224 RGB) &rarr; EfficientNet-B0 &rarr;
                Frame Probabilities &rarr; Mean Aggregation &rarr; Threshold Classification (0.45) &rarr; Final Result
            </p>
            <p class="dg-muted" style="margin-bottom: 0;">
                Aggregating probabilities across multiple frames reduces sensitivity to single-frame noise
                and transient face-detector artifacts.
            </p>
        </div>

        <div class="dg-card">
            <h4 style="margin-top: 0; color: #f8fafc;">Limitations</h4>
            <ul style="color: #cbd5e1; padding-left: 1.1rem; margin-bottom: 0;">
                <li>Trained and evaluated on the HiDF dataset; cross-dataset generalization to unseen generators or heavy social-media recompression is not guaranteed.</li>
                <li>Analyzes spatial facial crops per frame without explicit temporal or audio-visual modeling.</li>
                <li>Probabilities are uncalibrated neural network scores and should be treated as decision-support indicators rather than definitive proof.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="DeepGuard | Video Deepfake Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _render_header()

    with st.sidebar:
        st.markdown("### Navigation")
        section = st.radio(
            "Select section",
            options=["Home / Dashboard", "Video Detection", "About / Model Info"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            """
            <div class="dg-muted">
                <strong>Active Model:</strong> Experiment B<br/>
                <strong>Backbone:</strong> EfficientNet-B0<br/>
                <strong>Threshold:</strong> 0.45 (Mean FAKE Prob)<br/>
                <strong>Mode:</strong> Video Detection Only
            </div>
            """,
            unsafe_allow_html=True,
        )

    if section == "Home / Dashboard":
        _render_home()
    elif section == "Video Detection":
        _render_video_detection()
    else:
        _render_about()


if __name__ == "__main__":
    main()
