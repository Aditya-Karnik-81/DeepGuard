# DeepGuard — AI-Powered Video Deepfake Detection

**DeepGuard** is a video-only deepfake classification system built with PyTorch, EfficientNet-B0, OpenCV 4.x, and Streamlit. It analyzes uploaded videos by sampling frames, detecting and cropping facial regions, evaluating each face crop with a partially fine-tuned EfficientNet-B0 model, aggregating frame-level probabilities by mean FAKE score, and classifying at a validation-selected threshold of `0.45`.

> **Disclaimer:** DeepGuard is an academic research and classification system, not a definitive authenticity detector. Model probabilities are uncalibrated research scores and must not be presented as proof that media is fake or genuine.

---

## Key Features

- **Video-Only Deepfake Classification:** Supports `.mp4`, `.avi`, and `.mov` uploads via a dark-themed Streamlit interface (`app/app.py`).
- **Leakage-Safe Training & Splitting:** Splits the HiDF dataset strictly by `video_id` (`70%` train / `15%` validation / `15%` test) to prevent frame leakage.
- **Staged Transfer Learning & Fine-Tuning:** Compares frozen-backbone transfer learning (Experiment A) against partial fine-tuning of the final two EfficientNet-B0 feature blocks (Experiment B).
- **Consistent Video-Level Aggregation:** Aggregates frame-level `softmax(logits, dim=1)[:, 1]` scores using the mean FAKE probability per video and applies the validation-selected `0.45` threshold.
- **Safe Temporary Upload Handling:** Validates file format and size, processes uploads in temporary storage with immediate cleanup, and never accesses training or test datasets during GUI inference.

---

## Architecture

```text
Video Upload (MP4 / AVI / MOV)
  → Uniform Frame Sampling (16 frames)
  → OpenCV Haar Face Detection + 20% Padding
  → 224×224 RGB Crop & ImageNet Normalization
  → EfficientNet-B0 (Experiment B: Last 2 Feature Blocks + Classifier)
  → Frame-Level FAKE Probabilities (softmax[:, 1])
  → Mean Aggregation Across Detected Faces
  → Threshold Classification (≥ 0.45 → FAKE, < 0.45 → REAL)
```

---

## Dataset & Model Performance (HiDF Held-Out Test Set)

- **Raw Dataset:** 8,722 videos (4,361 REAL, 4,361 FAKE)
- **Processed Dataset:** 8,633 videos with detected faces (139,581 face crops; 89 videos had no detected faces)
- **Video-Level Splits:** Train = 6,043 videos (97,540 crops) | Validation = 1,295 videos (20,958 crops) | Test = 1,295 videos (21,083 crops)

Threshold `0.45` was selected exclusively on the 1,295-video validation split prior to final test evaluation:

| Metric | Experiment A (Baseline) | Experiment B (Fine-Tuned, Threshold 0.45) |
| :--- | :---: | :---: |
| **Accuracy** | 77.30% | **90.19%** |
| **Precision** | 76.38% | **90.62%** |
| **Recall** | 78.98% | **89.64%** |
| **F1-Score** | 77.66% | **90.13%** |
| **ROC-AUC** | 84.49% | **96.23%** |

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate      # WSL2 / Linux
# .\.venv\Scripts\Activate.ps1 # Windows PowerShell
pip install -r requirements.txt
```

### Trained Checkpoint Placement

Model checkpoints (`.pt` files) are excluded from Git via `.gitignore`. Before launching the GUI, place the trained Experiment B checkpoint locally at:

```text
checkpoints/experiment_b/best_model.pt
```

*(You can generate this checkpoint locally by running Experiment A followed by `python -m src.training.train_finetune --config configs/finetune_config.yaml`.)*

---

## Launching the Streamlit GUI

From the project root (`DeepGaurd/`):

```bash
streamlit run app/app.py
```

### Example Workflow

1. Open the **Home / Dashboard** page to review system overview and Experiment B benchmark metrics.
2. Switch to **Video Detection**, upload an `.mp4`, `.avi`, or `.mov` video, and click **Analyze Video**.
3. Inspect the predicted `REAL` or `FAKE` badge, mean FAKE probability bar, threshold (`0.45`), analyzed frame/face counts, duration, and expandable frame-level probability chart.

---

## Limitations

- Evaluated on the HiDF held-out test set; `90.19%` accuracy is not a guarantee of identical performance across unseen deepfake generators or heavily recompressed videos.
- Evaluates spatial facial crops per frame without explicit temporal or audio-visual modeling.
- Output probabilities are uncalibrated research scores and should not be used as definitive proof of authenticity.
