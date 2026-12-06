"""Build the formal academic DOCX project report for DeepGuard using pure-Python OOXML."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape
import zipfile

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCX_PATH = PROJECT_ROOT / "docs" / "DeepGuard_Project_Report.docx"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
EXP_B_DIR = PROJECT_ROOT / "outputs" / "experiment_b"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"


class DocxBuilder:
    """Minimal pure-Python OOXML (.docx) generator with headings, tables, and figures."""

    def __init__(self) -> None:
        self.body_parts: list[str] = []
        self.media_files: list[tuple[str, Path, str]] = []

    def add_paragraph(
        self,
        text: str = "",
        bold: bool = False,
        italic: bool = False,
        size_pt: int = 11,
        color_hex: str = "1F2937",
        align: str = "left",
        space_after: int = 120,
    ) -> None:
        rpr = (
            f'<w:rPr><w:color w:val="{color_hex}"/>'
            f'<w:sz w:val="{size_pt * 2}"/><w:szCs w:val="{size_pt * 2}"/>'
            f'{"<w:b/>" if bold else ""}{"<w:i/>" if italic else ""}</w:rPr>'
        )
        ppr = f'<w:pPr><w:jc w:val="{align}"/><w:spacing w:after="{space_after}"/></w:pPr>'
        runs = ""
        for idx, line in enumerate(text.split("\n")):
            br = "<w:br/>" if idx > 0 else ""
            runs += f'{br}<w:t xml:space="preserve">{escape(line)}</w:t>'
        self.body_parts.append(f"<w:p>{ppr}<w:r>{rpr}{runs}</w:r></w:p>")

    def add_heading(self, text: str, level: int = 1) -> None:
        size_pt = 16 if level == 1 else 13
        self.add_paragraph(
            text=text,
            bold=True,
            size_pt=size_pt,
            color_hex="142D5A",
            space_after=140,
        )

    def add_bullet(self, text: str) -> None:
        self.add_paragraph(text=f"•  {text}", space_after=80)

    def add_page_break(self) -> None:
        self.body_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def add_table(self, headers: list[str], rows: list[list[str]]) -> None:
        tbl_pr = (
            "<w:tblPr>"
            '<w:tblW w:w="9000" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:top w:val="single" w:sz="6" w:color="CBD5E1"/>'
            '<w:bottom w:val="single" w:sz="6" w:color="CBD5E1"/>'
            '<w:left w:val="single" w:sz="4" w:color="CBD5E1"/>'
            '<w:right w:val="single" w:sz="4" w:color="CBD5E1"/>'
            '<w:insideH w:val="single" w:sz="4" w:color="E2E8F0"/>'
            '<w:insideV w:val="single" w:sz="4" w:color="E2E8F0"/>'
            "</w:tblBorders>"
            "</w:tblPr>"
        )

        def _row_xml(cells: list[str], is_header: bool) -> str:
            out = ["<w:tr>"]
            for val in cells:
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="1E293B"/>' if is_header else ""
                color = "FFFFFF" if is_header else "1F2937"
                bold_tag = "<w:b/>" if is_header else ""
                out.append(
                    f"<w:tc><w:tcPr>{shd}"
                    '<w:tcMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/>'
                    '<w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>'
                    "</w:tcPr>"
                    f'<w:p><w:pPr><w:spacing w:after="0"/></w:pPr>'
                    f'<w:r><w:rPr><w:color w:val="{color}"/><w:sz w:val="20"/>{bold_tag}</w:rPr>'
                    f'<w:t xml:space="preserve">{escape(str(val))}</w:t></w:r></w:p></w:tc>'
                )
            out.append("</w:tr>")
            return "".join(out)

        all_rows = _row_xml(headers, is_header=True) + "".join(
            _row_xml(r, is_header=False) for r in rows
        )
        self.body_parts.append(f"<w:tbl>{tbl_pr}{all_rows}</w:tbl>")
        self.add_paragraph("", space_after=100)

    def add_figure(self, img_path: Path, caption: str, width_inches: float = 5.8) -> None:
        if not img_path.exists():
            self.add_paragraph(f"[Figure omitted — file not found: {img_path.name}]", italic=True)
            return

        with Image.open(img_path) as im:
            px_w, px_h = im.size
        cx = int(width_inches * 914400)
        cy = int(cx * (px_h / max(1, px_w)))

        rel_id = f"rId{len(self.media_files) + 1}"
        media_name = f"image{len(self.media_files) + 1}{img_path.suffix.lower()}"
        self.media_files.append((rel_id, img_path, media_name))
        doc_pr_id = len(self.media_files)

        drawing_xml = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="60"/></w:pPr>'
            f"<w:r><w:drawing>"
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{doc_pr_id}" name="{escape(media_name)}"/>'
            f'<a:graphic xmlns:a="{A_NS}">'
            f'<a:graphicData uri="{PIC_NS}">'
            f'<pic:pic xmlns:pic="{PIC_NS}">'
            f'<pic:nvPicPr><pic:cNvPr id="{doc_pr_id}" name="{escape(media_name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f"</pic:pic></a:graphicData></a:graphic>"
            f"</wp:inline></w:drawing></w:r></w:p>"
        )
        self.body_parts.append(drawing_xml)
        self.add_paragraph(caption, italic=True, size_pt=9, color_hex="4B5563", align="center")

    def save(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        document_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}" xmlns:wp="{WP_NS}">'
            f"<w:body>{''.join(self.body_parts)}"
            f'<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
            f'<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
            f"</w:body></w:document>"
        )

        rels_items = "".join(
            f'<Relationship Id="{rid}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="media/{mname}"/>'
            for rid, _, mname in self.media_files
        )
        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{rels_items}</Relationships>"
        )
        pkg_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>'
        )
        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="jpg" ContentType="image/jpeg"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>"
        )

        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("_rels/.rels", pkg_rels_xml)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            for _, src_path, mname in self.media_files:
                zf.write(src_path, f"word/media/{mname}")


def build_report() -> Path:
    doc = DocxBuilder()

    # 1. Title Page
    doc.add_paragraph("\n\n\n")
    doc.add_paragraph("DEEPGUARD", bold=True, size_pt=28, color_hex="142D5A", align="center", space_after=80)
    doc.add_paragraph(
        "AI-Powered Video Deepfake Detection Using EfficientNet-B0",
        bold=True,
        size_pt=16,
        color_hex="2563EB",
        align="center",
        space_after=240,
    )
    doc.add_paragraph(
        "Academic Project Report\n"
        "Computer Vision & Deep Learning\n\n"
        "Dataset: HiDF (8,722 Videos | 139,581 Face Crops)\n"
        "Model: EfficientNet-B0 (Experiment B — Partial Fine-Tuning)\n"
        "Interface: Streamlit Dark-Theme Web Application",
        size_pt=12,
        color_hex="374151",
        align="center",
    )
    doc.add_page_break()

    # 2. Abstract
    doc.add_heading("1. Abstract")
    doc.add_paragraph(
        "The rapid proliferation of generative facial manipulation techniques—commonly referred to as deepfakes—"
        "poses significant risks to digital media integrity, journalism, and personal privacy. This project presents "
        "DeepGuard, a video-only deepfake classification system built with PyTorch, OpenCV, and EfficientNet-B0. "
        "Using the HiDF dataset comprising 8,722 videos (4,361 REAL and 4,361 FAKE), the preprocessing pipeline "
        "samples frames uniformly, extracts 139,581 facial crops across 8,633 readable videos, and enforces strict "
        "video-level train/validation/test splitting (6,043 / 1,295 / 1,295 videos) to eliminate frame leakage. "
        "Two training experiments were conducted: Experiment A (frozen EfficientNet-B0 backbone, 2,562 trainable "
        "parameters) achieved 77.30% video-level test accuracy and 84.49% ROC-AUC, while Experiment B (partial "
        "fine-tuning of the final two feature blocks, 1,131,954 trainable parameters) achieved 90.19% accuracy, "
        "90.62% precision, 89.64% recall, 90.13% F1-score, and 96.23% ROC-AUC at a validation-selected threshold "
        "of 0.45. Finally, a dark-themed Streamlit application integrates the Experiment B model for end-to-end "
        "uploaded video analysis."
    )

    # 3. Introduction
    doc.add_heading("2. Introduction")
    doc.add_paragraph(
        "Advances in deep generative architectures, including autoencoders, generative adversarial networks (GANs), "
        "and diffusion models, have made realistic facial synthesis widely accessible. While beneficial in film and "
        "accessibility, synthetic facial manipulation can be misused for impersonation, fraud, and disinformation. "
        "DeepGuard addresses this challenge by providing a reproducible, modular machine learning pipeline and "
        "interactive interface dedicated exclusively to video deepfake classification."
    )

    # 4. Problem Statement
    doc.add_heading("3. Problem Statement")
    doc.add_paragraph(
        "Human observers struggle to reliably distinguish high-quality manipulated facial videos from authentic "
        "recordings. Furthermore, naive frame-level classifiers often suffer from data leakage when frames from "
        "the same video appear in both training and test splits, and single-frame predictions can be noisy. "
        "There is a need for a leakage-safe, video-level classification pipeline that aggregates facial evidence "
        "across multiple frames and presents uncalibrated research scores clearly without overstating certainty."
    )

    # 5. Objectives
    doc.add_heading("4. Objectives")
    for obj in (
        "Design a leakage-safe video preprocessing and dataset splitting pipeline grouped strictly by video_id.",
        "Train and evaluate an EfficientNet-B0 binary classifier (REAL = 0, FAKE = 1) using transfer learning and partial fine-tuning.",
        "Aggregate frame-level softmax probabilities into video-level predictions via mean FAKE probability.",
        "Select the operating classification threshold exclusively on the validation split before evaluating the held-out test set.",
        "Deliver a polished, video-only Streamlit GUI backed by the Experiment B checkpoint.",
    ):
        doc.add_bullet(obj)

    # 6. Literature Review
    doc.add_heading("5. Literature Review")
    doc.add_paragraph(
        "Early deepfake detection methods relied on handcrafted physiological cues such as eye-blinking patterns "
        "and head-pose inconsistencies. Subsequent convolutional neural network (CNN) approaches—including MesoNet, "
        "XceptionNet, and EfficientNet—demonstrated strong discriminative performance on facial crops by capturing "
        "subtle blending boundaries, texture anomalies, and compression artifacts. Transfer learning from ImageNet "
        "combined with targeted fine-tuning of upper convolutional blocks remains an effective baseline under "
        "consumer GPU memory constraints."
    )

    # 7. Existing System
    doc.add_heading("6. Existing System")
    doc.add_paragraph(
        "Many baseline academic scripts process every frame sequentially, mix frames across splits, or lack a "
        "unified inference interface. Without video-level grouping during splitting, accuracy metrics become "
        "artificially inflated due to identity memorization. Additionally, raw frame-level outputs without "
        "aggregation are sensitive to transient lighting or detector false positives."
    )

    # 8. Proposed System
    doc.add_heading("7. Proposed System")
    doc.add_paragraph(
        "DeepGuard implements a structured, end-to-end video classification pipeline: (1) uniform frame sampling, "
        "(2) OpenCV Haar Cascade face detection with 20% context padding, (3) 224x224 RGB crop normalization, "
        "(4) EfficientNet-B0 inference (Experiment B), (5) mean FAKE probability aggregation across detected faces, "
        "and (6) threshold-based video classification at 0.45 inside a responsive Streamlit web application."
    )

    # 9. System Architecture
    doc.add_heading("8. System Architecture")
    doc.add_paragraph(
        "The system separates offline training/evaluation from online Streamlit inference. During GUI inference, "
        "only the uploaded video is processed in temporary storage and cleaned up immediately afterward; training "
        "and test manifests are never accessed."
    )
    doc.add_figure(
        FIGURES_DIR / "system_architecture.png",
        "Figure 1: DeepGuard End-to-End Video Deepfake Detection Architecture.",
        width_inches=6.2,
    )

    # 10. Dataset Description
    doc.add_heading("9. Dataset Description")
    doc.add_paragraph(
        "DeepGuard uses the HiDF dataset containing 8,722 raw videos balanced equally across classes (4,361 REAL "
        "and 4,361 FAKE). During preprocessing, 8,633 videos yielded detectable faces (4,316 REAL and 4,317 FAKE), "
        "while 89 videos had no detectable faces. Across the 8,633 processed videos, 139,581 face crops were extracted "
        "and split 70% / 15% / 15% by unique video_id."
    )
    doc.add_table(
        ["Split", "Unique Videos", "Extracted Face Crops", "Share"],
        [
            ["Train", "6,043", "97,540", "70%"],
            ["Validation", "1,295", "20,958", "15%"],
            ["Test (Held-Out)", "1,295", "21,083", "15%"],
            ["Total Processed", "8,633", "139,581", "100%"],
        ],
    )

    # 11. Data Preprocessing
    doc.add_heading("10. Data Preprocessing")
    doc.add_paragraph(
        "Instead of decoding every frame, up to 16 uniformly spaced frames per video are sampled using OpenCV "
        "VideoCapture. Each crop is converted from BGR to RGB, resized to 224x224, and indexed in "
        "datasets/processed/manifest.csv with video_id, frame_number, timestamp_sec, and ground-truth label. "
        "Training applies horizontal flip, slight rotation (+/-10 degrees), and mild color jitter, whereas "
        "validation, testing, and GUI inference use deterministic resizing and ImageNet normalization only."
    )
    doc.add_figure(
        FIGURES_DIR / "preprocessing_pipeline.png",
        "Figure 2: Video Preprocessing and Leakage-Safe Splitting Pipeline.",
        width_inches=6.2,
    )

    # 12. Face Detection and Extraction
    doc.add_heading("11. Face Detection and Extraction")
    doc.add_paragraph(
        "Face detection is performed using OpenCV's Haar Cascade classifier (haarcascade_frontalface_default.xml) "
        "with a minimum face size of 40x40 pixels, up to 5 faces per frame sorted largest-first, and a 20% spatial "
        "margin around each bounding box to preserve jawline and hairline blending cues."
    )

    # 13. Model Architecture — EfficientNet-B0
    doc.add_heading("12. Model Architecture — EfficientNet-B0")
    doc.add_paragraph(
        "DeepGuardModel wraps torchvision's ImageNet-pretrained EfficientNet-B0 feature extractor followed by "
        "global average pooling, a Dropout(p=0.30) layer, and a 2-unit Linear classification head outputting raw "
        "logits (0 = REAL, 1 = FAKE). Softmax is applied only during evaluation and inference."
    )
    doc.add_figure(
        FIGURES_DIR / "model_workflow.png",
        "Figure 3: EfficientNet-B0 Partial Fine-Tuning Workflow (Experiment B).",
        width_inches=4.2,
    )

    # 14. Transfer Learning
    doc.add_heading("13. Transfer Learning")
    doc.add_paragraph(
        "ImageNet pretraining provides rich low- and mid-level edge, texture, and shape representations. "
        "DeepGuard first trains only the classification head (Experiment A) to establish a stable baseline, "
        "and then unfreezes the upper feature blocks (Experiment B) so high-level representations adapt to "
        "deepfake-specific facial artifacts."
    )

    # 15. Experiment A — Baseline Training
    doc.add_heading("14. Experiment A — Baseline Training")
    doc.add_paragraph(
        "In Experiment A, the entire EfficientNet-B0 feature extractor was frozen and only the classification head "
        "(2,562 trainable parameters) was trained using AdamW (lr=3e-4, weight_decay=1e-4). Early stopping "
        "triggered after Epoch 9, with best validation performance at Epoch 4 (val_loss = 0.5705, val_acc = 70.10%). "
        "On the held-out test set (1,295 videos), Experiment A achieved 77.30% accuracy and 84.49% ROC-AUC."
    )

    # 16. Experiment B — Fine-Tuning
    doc.add_heading("15. Experiment B — Fine-Tuning")
    doc.add_paragraph(
        "Experiment B initialized from Experiment A's best checkpoint (model_state_dict only) and unfroze the "
        "final two EfficientNet-B0 feature blocks alongside the classifier head, yielding 1,131,954 trainable "
        "parameters. Differential learning rates were applied via AdamW: 0.00001 for the unfrozen backbone blocks "
        "and 0.0001 for the classifier head, with weight decay 0.0001 and CosineAnnealingLR over 15 epochs. "
        "Best validation loss reached 0.3647 (Epoch 14), with 82.74% validation accuracy at Epoch 15."
    )

    # 17. Training Configuration
    doc.add_heading("16. Training Configuration")
    doc.add_table(
        ["Parameter", "Experiment A (Baseline)", "Experiment B (Fine-Tuning)"],
        [
            ["Backbone", "EfficientNet-B0 (ImageNet)", "EfficientNet-B0 (from Exp A best)"],
            ["Trainable Parameters", "2,562 (Head only)", "1,131,954 (Last 2 blocks + Head)"],
            ["Optimizer", "AdamW (lr=3e-4)", "AdamW (bb=1e-5, head=1e-4)"],
            ["Weight Decay", "0.0001", "0.0001"],
            ["Batch Size / AMP", "32 / CUDA Mixed Precision", "32 (OOM fallback 16) / CUDA AMP"],
            ["Loss / Scheduler", "CrossEntropyLoss / CosineAnnealingLR", "CrossEntropyLoss / CosineAnnealingLR"],
            ["Max Epochs / Patience", "15 / 5 (val_loss)", "15 / 5 (val_loss)"],
        ],
    )
    doc.add_figure(
        FIGURES_DIR / "training_comparison.png",
        "Figure 4: Validation Loss and Accuracy Progression (Experiment A vs Experiment B).",
        width_inches=6.0,
    )

    # 18. Evaluation Metrics and Their Formulas
    doc.add_heading("17. Evaluation Metrics and Their Formulas")
    doc.add_paragraph(
        "Video-level evaluation aggregates per-frame FAKE probabilities by arithmetic mean per video_id and "
        "computes standard binary classification metrics (TP = True Positive FAKE, TN = True Negative REAL, "
        "FP = False Positive, FN = False Negative):"
    )
    for formula in (
        "Accuracy = (TP + TN) / (TP + TN + FP + FN)",
        "Precision = TP / (TP + FP)",
        "Recall (Sensitivity) = TP / (TP + FN)",
        "F1-Score = 2 * (Precision * Recall) / (Precision + Recall)",
        "ROC-AUC = Area under the True Positive Rate vs. False Positive Rate curve across thresholds.",
    ):
        doc.add_bullet(formula)

    # 19. Experimental Results
    doc.add_heading("18. Experimental Results")
    doc.add_paragraph(
        "Before touching the held-out test set, a validation-only threshold sweep (0.10 to 0.90 in 0.05 steps) "
        "was conducted for Experiment B on the 1,295 validation videos. Threshold 0.45 was selected on validation "
        "(validation accuracy: 89.73%, precision: 88.84%, recall: 90.90%, F1-score: 89.86%). Evaluating "
        "checkpoints/experiment_b/best_model.pt on the untouched 1,295-video test set at threshold 0.45 yielded: "
        "Accuracy = 90.19%, Precision = 90.62%, Recall = 89.64%, F1-score = 90.13%, and ROC-AUC = 96.23%."
    )
    doc.add_figure(
        EXP_B_DIR / "threshold_analysis.png",
        "Figure 5: Experiment B Validation-Set Threshold Sweep (Selected Threshold = 0.45).",
        width_inches=5.6,
    )
    doc.add_figure(
        EXP_B_DIR / "video_roc_curve.png",
        "Figure 6: Experiment B Held-Out Video-Level Test ROC Curve (AUC = 0.9623).",
        width_inches=5.0,
    )

    # 20. Confusion Matrix
    doc.add_heading("19. Confusion Matrix")
    doc.add_paragraph(
        "On the 1,295 held-out test videos (648 REAL, 647 FAKE) at threshold 0.45, Experiment B produced "
        "TN = 588, FP = 60, FN = 67, and TP = 580."
    )
    doc.add_table(
        ["Actual \\ Predicted", "Predicted REAL (0)", "Predicted FAKE (1)"],
        [
            ["Actual REAL (0)", "588 (TN)", "60 (FP)"],
            ["Actual FAKE (1)", "67 (FN)", "580 (TP)"],
        ],
    )
    doc.add_figure(
        EXP_B_DIR / "video_confusion_matrix.png",
        "Figure 7: Experiment B Video-Level Test Confusion Matrix (Threshold = 0.45).",
        width_inches=4.6,
    )

    # 21. Comparison Between Experiment A and B
    doc.add_heading("20. Comparison Between Experiment A and B")
    doc.add_table(
        ["Metric", "Experiment A (Baseline)", "Experiment B (Fine-Tuned)"],
        [
            ["Accuracy", "77.30%", "90.19%"],
            ["Precision", "76.38%", "90.62%"],
            ["Recall", "78.98%", "89.64%"],
            ["F1-Score", "77.66%", "90.13%"],
            ["ROC-AUC", "84.49%", "96.23%"],
        ],
    )
    doc.add_figure(
        FIGURES_DIR / "experiment_comparison.png",
        "Figure 8: Held-Out Video-Level Test Performance Comparison (Experiment A vs Experiment B).",
        width_inches=5.8,
    )

    # 22. GUI Implementation
    doc.add_heading("21. GUI Implementation")
    doc.add_paragraph(
        "The Streamlit application (app/app.py) provides a dark-first interface with deep charcoal backgrounds, "
        "subtle blue accents, and three sections: Home / Dashboard, Video Detection, and About / Model Info. "
        "It accepts MP4, AVI, and MOV uploads, validates file size and format, saves uploads temporarily with "
        "guaranteed cleanup, runs VideoPredictor with checkpoints/experiment_b/best_model.pt at threshold 0.45, "
        "and displays the classification badge, mean FAKE probability bar, face/frame counts, duration, and "
        "uncalibrated-score disclaimer."
    )

    # 23. System Requirements
    doc.add_heading("22. System Requirements")
    doc.add_table(
        ["Component", "Specification"],
        [
            ["Operating System", "WSL2 Ubuntu / Linux (training & inference) or Windows 11"],
            ["Python", "Python 3.13+"],
            ["GPU (Training)", "NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) with CUDA"],
            ["Core Libraries", "PyTorch, Torchvision, OpenCV, NumPy, Pandas, Scikit-learn, Matplotlib, Streamlit"],
        ],
    )

    # 24. Limitations
    doc.add_heading("23. Limitations")
    for lim in (
        "Evaluated on the HiDF held-out split; 90.19% test accuracy does not guarantee identical performance across unseen deepfake generators or heavily recompressed social-media videos.",
        "Processes spatial facial crops per frame without explicit temporal sequence modeling or audio-visual synchronization analysis.",
        "Haar Cascade face detection can miss extreme profile poses or heavy occlusions (89 videos in HiDF had no detected faces).",
        "Model probabilities are uncalibrated research scores and must not be presented as definitive proof of authenticity.",
    ):
        doc.add_bullet(lim)

    # 25. Future Scope
    doc.add_heading("24. Future Scope")
    for fut in (
        "Upgrade face detection to RetinaFace or MTCNN for improved robustness to profile poses and low light.",
        "Incorporate temporal modeling (e.g., 3D CNNs or Transformer aggregation over frame embeddings).",
        "Perform probability calibration (temperature scaling) and cross-dataset evaluation (FaceForensics++, Celeb-DF).",
    ):
        doc.add_bullet(fut)

    # 26. Conclusion
    doc.add_heading("25. Conclusion")
    doc.add_paragraph(
        "DeepGuard demonstrates that leakage-safe video-level splitting, targeted partial fine-tuning of "
        "EfficientNet-B0, and validation-guided threshold selection substantially improve deepfake video "
        "classification—raising held-out test accuracy from 77.30% (Experiment A) to 90.19% (Experiment B) "
        "and ROC-AUC from 84.49% to 96.23%. Paired with an isolated Streamlit video detection interface, "
        "DeepGuard provides a complete, reproducible academic baseline."
    )

    # 27. References
    doc.add_heading("26. References")
    for ref in (
        "[1] Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.",
        "[2] Rossler, A., et al. (2019). FaceForensics++: Learning to Detect Manipulated Facial Images. ICCV.",
        "[3] Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features. CVPR.",
        "[4] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS.",
        "[5] HiDF Video Deepfake Dataset — Project Experimental Corpus (8,722 Videos).",
    ):
        doc.add_paragraph(ref, space_after=80)

    doc.save(DOCX_PATH)
    print(f"Saved academic report to {DOCX_PATH}")
    return DOCX_PATH


if __name__ == "__main__":
    build_report()
