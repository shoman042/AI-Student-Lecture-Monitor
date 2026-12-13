# AI Student Lecture Monitor

A real-time computer vision system that watches a student through a laptop webcam during an online lecture or study session and reports three kinds of distraction: **phone usage**, **looking away from the screen**, and **head down**. Alerts are raised only when a behavior persists, an **Attention Score** is computed for the session, and everything is shown in a live Streamlit dashboard. All video is processed locally.

> **Status:** research prototype built for a university course. It has been evaluated on a small number of participants and, in its live tests, on a single user. See [Limitations](#13-limitations-and-future-improvements) before relying on any number in this document.

## Table of contents

1. [Key features](#1-key-features)
2. [System architecture](#2-system-architecture)
3. [Project modules](#3-project-modules)
4. [Technology stack](#4-technology-stack)
5. [Repository structure](#5-repository-structure)
6. [Dataset and data preparation](#6-dataset-and-data-preparation)
7. [Model training and evaluation](#7-model-training-and-evaluation)
8. [Installation and setup](#8-installation-and-setup)
9. [How to run](#9-how-to-run)
10. [Configuration and model weights](#10-configuration-and-model-weights)
11. [Results and visualizations](#11-results-and-visualizations)
12. [Privacy and ethics](#12-privacy-and-ethics)
13. [Limitations and future improvements](#13-limitations-and-future-improvements)
14. [Team and contributions](#14-team-and-contributions)
15. [License and acknowledgments](#15-license-and-acknowledgments)

## 1. Key features

- **Three behaviors detected live:** phone usage, looking away, head down; plus a `focused` state.
- **Per-user calibration:** the first 8 seconds of a session define the user's "looking at the screen" baseline, with an automatic stability check and one-key recalibration.
- **Head pose and gaze from a webcam:** MediaPipe Face Mesh landmarks, `solvePnP` head pose, iris position, and *residual gaze features* so that moving the head while the eyes stay on the screen is still `focused`.
- **Temporal logic:** probability smoothing, a minimum confidence, a hold time (default 3 s) with a duty-cycle rule, and an Attention Score.
- **Streamlit dashboard:** live video, current state, alerts, counters, calibration progress, recalibration button, and a downloadable session report (CSV and JSON). Nothing is saved automatically.
- **Plain live test script** with no saving options at all.
- **Evaluation tooling:** guided test sessions with automatic ground truth, event-level evaluation, offline replay of the alert logic, hold-time ablation, YOLO evaluation on the classroom test split and on webcam images, and an error-analysis script.
- **Leakage-aware data splits:** temporal-block split for the classroom dataset and participant-level split for the webcam dataset, with fixed seeds.

## 2. System architecture

### 2.1 Runtime data flow

```mermaid
flowchart LR
    CAM["Webcam or video file"] --> FRAME["Frame"]

    FRAME --> FM["MediaPipe Face Mesh"]
    FM --> FEAT["Head pose and eye features<br/>solvePnP, iris position"]
    FEAT --> CAL["Per-user calibration<br/>8 s baseline"]
    CAL --> RESID["Residual gaze features"]
    RESID --> RF["Random Forest<br/>focused / head_down / looking_away"]
    RF --> SMOOTH["Probability smoothing<br/>and minimum confidence"]

    FRAME --> YOLO["YOLOv8n phone detector<br/>COCO cell phone or webcam model"]
    YOLO --> BOXF["Box filters<br/>confidence, min area, aspect ratio"]

    SMOOTH --> ALERT["Alert logic<br/>hold time, grace, duty cycle"]
    BOXF --> ALERT
    ALERT --> SCORE["Attention Score"]

    ALERT --> UI["Streamlit dashboard<br/>or live_test overlay"]
    SCORE --> UI
    UI --> REPORT["Session report<br/>CSV and JSON download"]
    ALERT --> LOGS["pipeline.py logs<br/>frames.csv, alerts.csv, summary.json"]
```

### 2.2 Offline workflow (data, training, evaluation)

```mermaid
flowchart LR
    RAW1["Roboflow classroom dataset"] --> SPLIT1["Temporal-block split<br/>and YOLO dataset build"]
    SPLIT1 --> TRAIN1["YOLOv8n fine-tuning<br/>Colab notebook"]
    TRAIN1 --> EVAL1["eval_yolo.py<br/>test split and webcam images"]

    WEB["Webcam recordings<br/>record_webcam.py"] --> SPLIT2["Participant-level split"]
    SPLIT2 --> FEAT2["extract_features.py and<br/>extract_features_v2.py"]
    FEAT2 --> TRAIN2["train_b3*.py<br/>Random Forest, calibration, residual"]
    TRAIN2 --> EVAL2["lopo_residual.py, ablate_features_v2.py<br/>error_analysis.py gaze"]

    WEB --> AUTO["autolabel_world.py<br/>YOLO-World boxes"]
    AUTO --> TRAIN3["YOLOv8n phone detector<br/>phone_auto"]
    TRAIN3 --> EVAL3["eval_phone_auto.py"]

    TRAIN1 --> MODELS["experiments/"]
    TRAIN2 --> MODELS
    TRAIN3 --> MODELS
    MODELS --> RUNTIME["Runtime pipeline<br/>and dashboard"]
```

## 3. Project modules

### Module A: phone detection (YOLOv8n)

- **Purpose:** decide, every few frames, whether a phone is visible.
- **Techniques and libraries:** Ultralytics YOLOv8n (PyTorch). Boxes are filtered by confidence (default 0.40), minimum area (0.3 % of the frame) and maximum aspect ratio (2.5), which removes pens and glasses.
- **Three detectors exist, and the default is COCO:**
  1. **Pretrained COCO `cell phone` (class 67)** from `yolov8n.pt`. This is what the live system uses by default.
  2. **Classroom fine-tuned models** (`experiments/full_ft`, `frozen`, `no_aug`), trained on a classroom-behavior dataset. They reach about 0.95 mAP50 on the classroom test split but detect **0 of 459** phone frames in webcam images, because the dataset's `using_phone` class marks a distant student, not a phone. They are kept for the fine-tuning and ablation study.
  3. **Webcam fine-tuned model** (`experiments/phone_auto`), trained on webcam frames whose boxes were generated automatically with YOLO-World. It detects more phone frames than COCO on held-out participants in static images; its live comparison against COCO is still pending (see [Results](#11-results-and-visualizations)).
- **Important scripts:** `src/detection/eval_yolo.py`, `src/detection/error_analysis.py`, `src/detection/eval_phone_auto.py`, `src/data/autolabel_world.py`, `src/data/check_boxes.py`; training notebook in `notebooks/`.
- **Inputs and outputs:** a BGR frame in; a list of phone boxes (with confidence) out.
- **Integration:** selected with `--phone-model` in `src/temporal/pipeline.py` and with the *Phone detector* selector in the dashboard.

### Module B: gaze estimation and head pose (MediaPipe and Random Forest)

- **Purpose:** classify the user's state as `focused`, `head_down` or `looking_away`.
- **Techniques and libraries:** MediaPipe Face Mesh (static image mode, iris refinement); `solvePnP` on six landmarks for pitch, yaw and roll; iris position along the eye axis, vertical eye offset and eye openness; per-user calibration (median over the first 8 s, robust stability check); residual gaze features (head rotation minus what the eyes compensate, fitted with Huber regression); a 200-tree Random Forest with balanced class weights (scikit-learn).
- **Important scripts:** `src/gaze_pose/extract_features.py`, `extract_features_v2.py`, `train_b3.py`, `train_b3_headmove.py`, `train_b3_residual.py`, `ablate_features_v2.py`, `gaze_residual.py`, `lopo_residual.py`, `tune_min_conf.py`, `inspect_focused.py`, `add_participants.py`.
- **Inputs and outputs:** webcam frames in; state probabilities out. Models are stored as `.joblib` files (`experiments/gaze_clf3_resid.joblib` is the default; `gaze_clf3_calib.joblib` and `gaze_clf3.joblib` are earlier variants kept for the ablation).
- **Integration:** loaded by `GazeModule` in `src/temporal/pipeline.py`; calibration starts automatically when the model name contains `calib` or `resid`.

### Module C: temporal analysis, attention score, alerts and dashboard

- **Purpose:** turn per-frame predictions into stable alerts and a session score.
- **Logic:**
  - probabilities are averaged over the last 0.8 s; a distraction state is accepted only if its probability is at least 0.55, otherwise the frame counts as `focused`;
  - an alert fires when a behavior lasts at least `--hold` seconds (default 3), is active at that moment, and was active for at least 70 % of that time; gaps shorter than 0.5 s are bridged;
  - `Attention Score = 100 x (1 - T_violation / T_valid)`, where `T_violation` is the time with at least one active alert and `T_valid` is the session time minus periods in which the face is missing for more than 10 s.
- **Important scripts:**
  - `src/temporal/pipeline.py`: recording and evaluation pipeline (writes logs unless `--no-save`);
  - `src/temporal/live_test.py`: plain live test, saves nothing;
  - `src/app/dashboard.py` and `src/app/engine.py`: Streamlit interface and the monitoring logic behind it;
  - `src/temporal/analyze_run.py`, `eval_events.py`, `replay_alerts.py`, `hold_sweep.py`: analysis of recorded sessions.
- **Inputs and outputs:** per-frame Module A and B outputs in; alerts, score, on-screen overlay, and (for `pipeline.py`) `frames.csv`, `alerts.csv`, `summary.json`, `gt.csv` out.

### Data preparation and evaluation components

- `src/data/`: dataset splitting and building, leakage and consistency checks, zero-shot baseline, webcam recorder, automatic phone labeling.
- `src/utils.py`: fixed random seeds (`set_seed`).
- `data/splits/`: the exact image lists used for training, validation and testing.

## 4. Technology stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Computer vision | OpenCV (including `solvePnP`), MediaPipe Face Mesh |
| Deep learning | PyTorch (through Ultralytics), Ultralytics YOLOv8n, YOLO-World (automatic labeling only) |
| Machine learning | scikit-learn (Random Forest, Huber regression, leave-one-group-out), joblib |
| Data processing | NumPy, pandas |
| Dashboard and visualization | Streamlit, Matplotlib |
| Storage and formats | CSV, JSON, YOLO text labels, `.joblib`, `.pt` |
| Experimentation | Google Colab (Tesla T4) for YOLO training; Windows laptop with an NVIDIA GeForce RTX 4050 for local runs |

## 5. Repository structure

```text
.
|-- README.md
|-- requirements.txt            core dependencies
|-- requirements-dev.txt        optional tools (dataset rebuilding, YOLO-World labeling)
|-- docs/                       project documentation (Word/PDF)
|-- notebooks/                  Colab notebook used to train the YOLO models
|-- data/
|   |-- splits/                 fixed split files (webcam csv files, Roboflow split lists)
|   `-- features/               extracted gaze features (features.csv, features_v2.csv)
|-- experiments/
|   |-- full_ft/ frozen/ no_aug/  YOLO runs on the classroom data (weights, curves, results.csv)
|   |-- phone_auto/             webcam phone detector (see Module A)
|   `-- gaze_clf3*.joblib       Module B models
|-- reports/                    result tables (csv) and recorded live sessions
`-- src/
    |-- utils.py
    |-- data/                   splits, checks, recorder, automatic labeling
    |-- detection/              eval_yolo.py, error_analysis.py, eval_phone_auto.py
    |-- gaze_pose/              features, training, ablations, residual model
    |-- temporal/               pipeline, live test, analysis tools
    `-- app/                    dashboard.py, engine.py
```

Private or large data (webcam images, the raw and converted datasets, auto-labeled phone images) exists only on the author's machine and is excluded by `.gitignore`.

## 6. Dataset and data preparation

### 6.1 Classroom behavior dataset (Module A, classroom models)

- **Source:** a public classroom-behavior dataset from Roboflow Universe, exported in YOLOv8 format. The project name, URL and license are recorded in `data/README.md`. The dataset is **not included** in this repository.
- **Classes:** `hand_raising`, `learning_over_the_table`, `reading`, `using_phone`, `writing`, and `bowing_the_head` (about 20 training boxes, excluded from evaluation).
- **Finding:** the median `using_phone` box is 30 x 98 pixels (a seated person). About 90 % overlap a COCO `person` prediction and none overlaps a COCO `cell phone`, so the class means *a student using a phone*, not the phone.
- **Split:** temporal-block split (consecutive frames stay together). Training 1,725 images, validation 98, test 137 (`using_phone` boxes: 2,516 / 114 / 134). Models are trained on all classes; `using_phone` is reported separately.

### 6.2 Webcam dataset (Module B and webcam phone model)

- **Source:** recorded with `src/data/record_webcam.py` with the consent of the participants. It contains people's faces and is **not published**.
- **Labels (image level):** `focused`, `looking_away`, `head_down`, `phone`.
- **Participants and split:** eight participants. Training p01, p02, p04, p05, p08; validation p07; test p06; and p09 as a separate head-movement test person (139 `focused` images with head movement). Participants never appear in more than one split.
- **Features:** `data/features/features.csv` and `features_v2.csv` contain numbers only (head pose, iris ratios, eye features), not images.
- **Face detection:** a face is found in about 88 to 89 % of the images; the misses are mostly head-down poses and keep an indicator in the features.

### 6.3 Webcam phone boxes (automatic labels)

The 459 webcam frames labeled `phone` have no boxes. Boxes were generated with YOLO-World (`yolov8s-worldv2`, prompt `"mobile phone"`, confidence 0.10), filtered by the same size and aspect rules as the pipeline, and written in YOLO format together with random negative frames. 347 of 459 phone frames (76 %) received a box. These are **automatic labels, not ground truth**; a first attempt that pre-labeled boxes with COCO was discarded because COCO would have been scored on its own answers. The images stay local in `data/phone_auto/`.

### 6.4 Leakage prevention and validation

- temporal-block split for the classroom dataset and participant-level split for the webcam dataset (`src/data/split_roboflow_blocks.py`, `src/data/split_webcam_dataset.py`);
- consistency and leakage checks: `check_leakage.py`, `check_split_lists.py`, `check_frame_gaps.py`, `check_webcam_dataset.py`;
- split files are stored in `data/splits/` and all random seeds are fixed to 42;
- test sets are used only for final evaluation; models are selected on validation data.

## 7. Model training and evaluation

All numbers below come from the project's evaluation runs. Training, validation, test and ablation results are kept separate.

### 7.1 Module A on the classroom dataset (YOLOv8n, 50 epochs, image size 640, seed 42)

Trained on Google Colab (Tesla T4). Full fine-tuning, frozen backbone (`freeze=10`), and no mosaic/flip/color jitter (this run still used scale, translation, erasing and RandAugment, so it is not augmentation-free).

**Validation (98 images):**

| Run | Precision | Recall | mAP50 | mAP50-95 | `using_phone` mAP50 / mAP50-95 |
|---|---|---|---|---|---|
| Full fine-tuning | 0.912 | 0.895 | 0.937 | 0.767 | 0.918 / 0.730 |
| Frozen backbone | 0.849 | 0.841 | 0.887 | 0.689 | 0.858 / 0.652 |
| No mosaic, flip, color jitter | 0.922 | 0.931 | 0.945 | 0.791 | not recorded |

**Test (137 images, each model evaluated once):**

| Run | Precision | Recall | mAP50 | mAP50-95 | `using_phone` mAP50 / mAP50-95 |
|---|---|---|---|---|---|
| Full fine-tuning | 0.936 | 0.898 | 0.947 | 0.780 | 0.942 / 0.770 |
| Frozen backbone | 0.847 | 0.829 | 0.901 | 0.697 | 0.899 / 0.704 |
| No mosaic, flip, color jitter | 0.932 | 0.939 | 0.958 | 0.804 | 0.950 / 0.780 |

Full fine-tuning beats the frozen backbone by 4.6 points of mAP50 and 8.3 points of mAP50-95 on test. The no-augmentation run is slightly higher on this in-distribution test; with 137 images that difference is within noise. The zero-shot COCO baseline scores zero on the classroom `using_phone` boxes (different meaning).

### 7.2 Phone detection on webcam images (domain gap)

Image-level evaluation on 1,998 webcam images (459 labeled `phone`, 1,539 other):

| Detector | Confidence | Recall on phone images | False positive rate on other images |
|---|---|---|---|
| Classroom models (all three) | 0.25 / 0.40 | 0.000 | at most 0.004 |
| COCO `cell phone` | 0.25 | 0.802 (precision 0.984) | 0.004 |
| COCO `cell phone` | 0.40 | 0.647 (precision 0.993) | 0.001 |

### 7.3 Webcam phone model (`phone_auto`)

Trained with `yolov8n.pt`, 50 epochs, image size 640, seed 42, batch 8 (0.168 h on an RTX 4050 laptop GPU). Ultralytics validation on p05 (88 images, 28 boxes) reports precision 0.959, recall 0.964, mAP50 0.987, mAP50-95 0.871; this measures agreement with the automatic labels and is **not comparable with COCO**.

Image-level comparison without boxes (`src/detection/eval_phone_auto.py`) on p05 and p06 (98 phone frames, 230 frames without a phone). p05 was used to choose the checkpoint; p06 never was.

| Detector | Confidence | Detection rate (p05 + p06) | False frames | Detection rate (p06 only) |
|---|---|---|---|---|
| COCO `cell phone` | 0.25 | 68 / 98 (0.694) | 0 / 230 | 40 / 62 (0.645) |
| `phone_auto` | 0.25 | 80 / 98 (0.816) | 1 / 230 | 51 / 62 (0.823) |
| COCO `cell phone` | 0.40 | 50 / 98 (0.510) | 0 / 230 | 27 / 62 (0.435) |
| `phone_auto` | 0.40 | 77 / 98 (0.786) | 1 / 230 | 49 / 62 (0.790) |

The pipeline box filters were not applied in this comparison. The pen, glasses and empty-hand cases are not covered by these negatives, so the **live comparison remains pending and COCO stays the default**.

### 7.4 Module B (3 classes)

**Official split, before p08 was added** (train p01, p02, p04, p05; validation p07; test p06):

| Model | Validation accuracy / macro-F1 | Test accuracy / macro-F1 |
|---|---|---|
| Random Forest, no calibration | 0.754 / 0.631 | 0.919 / 0.920 |
| Random Forest, per-user calibration | 0.957 / 0.957 | 0.895 / 0.897 |

**Leave-one-person-out** (mean over participants): without calibration accuracy 0.827, macro-F1 0.806 (std 0.117); with calibration accuracy 0.878, macro-F1 0.880 (std 0.076).

**Feature ablation** (calibrated, leave-one-person-out macro-F1): full 0.880; without absolute yaw 0.881; signed yaw 0.878; eyes + pitch 0.870; eyes only 0.740; tilt-independent eye features (v2) + pitch 0.871; v2 + pitch + yaw 0.878; v2 all 0.877; v2 eyes only 0.823. The v2 features improve the eyes-only model but not the full model.

**Residual gaze features** (leave-one-person-out, p09 held out as a new head-moving person): original features macro-F1 0.879 and p09 `focused` rate 0.338; residual features only 0.870 and 0.898; combined 0.884 and 0.416. On the held-out test participant p06 the residual model scored macro-F1 0.880 against 0.905, and for p08 held out it did not help (focused recall 0.662 against 0.714). The evidence rests on one head-moving test person.

### 7.5 Live guided evaluation (one user, two sessions per model, hold 3 s)

Each session has four expected events (head down, look left, look right, phone) and a pen/glasses phase with no expected alert.

- **Original features:** 4 of 4 events detected, but the alert fired before the event ended for only 3 of 4 in both sessions (the `head_down` alert came 10 to 11 s after the event began, after it had ended); no false alarms.
- **Residual model (default):** 4 of 4 events detected and in time in both sessions; one false alarm in the first session, none in the second; `head_down` delay 4.0 and 2.6 s; `looking_away` is about 1.4 s slower.
- **Hold-time ablation:** at hold 4 s the original model keeps 3 and 1 of 4 events, the residual model 4 and 3. Hold 3 s is the default.

These sessions use scripted behavior from the user who is also in the training data, so the false-alarm difference between zero and one is not statistically meaningful.

### 7.6 Speed

On the development laptop the full pipeline ran at about 20.8 to 24.4 frames per second (MediaPipe about 7.5 to 8.8 ms, Random Forest about 14 to 15 ms, phone detector 33 to 54 ms per run on every third frame).

## 8. Installation and setup

### Prerequisites

- Windows 10/11 (developed and run on Windows); a webcam.
- **Python 3.12** (developed and tested on 3.12.10; other versions are not tested).
- `git` (only if you install the optional YOLO-World/CLIP dependency).
- An NVIDIA GPU is optional: the dashboard and live test run on a CPU.

### Steps (Windows CMD)

```bat
git clone <your-repository-url> lecture-monitor
cd lecture-monitor
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**GPU (optional):** before `pip install -r requirements.txt`, install a CUDA build of PyTorch with the command shown on https://pytorch.org/get-started/locally . The project was developed with `torch 2.14.1+cu130` and Ultralytics 8.4.215 on an RTX 4050 laptop GPU. If a `requirements-lock.txt` is present, it records the exact versions of that environment.

**Optional tools** (rebuilding datasets, automatic phone labeling):

```bat
pip install -r requirements-dev.txt
```

### Notes

- The code uses MediaPipe's legacy `mediapipe.solutions.face_mesh` API.
- Keyboard shortcuts in the OpenCV window (`q`, `c`) require the **English keyboard layout**.
- On Windows, YOLO evaluation and training run with `workers=0`; otherwise a "paging file is too small" error can occur.

## 9. How to run

All commands run from the project root with the virtual environment activated.

### Dashboard

```bat
streamlit run src/app/dashboard.py
```

Tick *Start session*, sit still and look at the screen center for the 8-second calibration, then work normally. *Recalibrate* restarts the calibration. The sidebar selects the Module B model and the phone detector (COCO or the webcam model). When you untick *Start session* a report with download buttons appears. Nothing is saved automatically.

### Plain live test (saves nothing)

```bat
python -W ignore src/temporal/live_test.py --debug
```

Press `q` to quit and `c` to recalibrate.

### Recording and evaluation pipeline

```bat
python -W ignore src/temporal/pipeline.py --guided --debug --tag g1
python src/temporal/analyze_run.py reports/pipeline/live__g1
python src/temporal/eval_events.py reports/pipeline/live__g1 reports/pipeline/live__g1/gt.csv
python src/temporal/replay_alerts.py reports/pipeline/live__g1 --hold 2
python src/temporal/hold_sweep.py reports/pipeline/live__g1 --holds 1 2 3 4 5
```

- `--guided` shows on-screen instructions and writes the ground truth automatically; `--guided move` is a head-movement-only false-alarm test.
- `--no-save` runs the pipeline without writing any file.
- `--phone-model experiments/phone_auto/weights/best.pt` uses the webcam phone model instead of COCO.
- All options: `python src/temporal/pipeline.py --help`.

### Module B

```bat
python -W ignore src/gaze_pose/extract_features.py
python -W ignore src/gaze_pose/extract_features_v2.py
python -W ignore src/gaze_pose/train_b3.py
python -W ignore src/gaze_pose/train_b3_residual.py
python -W ignore src/gaze_pose/lopo_residual.py
python -W ignore src/gaze_pose/ablate_features_v2.py data/features/features_v2.csv
```

These need the private webcam images (or at least `data/features/*.csv`) and write to `experiments/` and `reports/`. `src/gaze_pose/add_participants.py` appends later participants once and must not be run twice.

### YOLO training and evaluation

```bat
yolo detect train model=yolov8n.pt data=data/yolo_blocks/data.yaml epochs=50 imgsz=640 batch=16 seed=42 deterministic=True workers=0 project=experiments name=full_ft exist_ok=True
python -W ignore src/detection/eval_yolo.py test
python -W ignore src/detection/eval_yolo.py webcam
python -W ignore src/detection/error_analysis.py yolo
python -W ignore src/detection/error_analysis.py gaze
```

The three classroom runs were trained in the Colab notebook in `notebooks/` (full fine-tuning, `freeze=10`, and no mosaic/flip/color jitter). `--help` lists the options of `eval_yolo.py` and `error_analysis.py`.

### Webcam phone model

```bat
python src/data/autolabel_world.py
python src/data/check_boxes.py
yolo detect train model=yolov8n.pt data=data/phone_auto/data.yaml epochs=50 imgsz=640 seed=42 batch=8 workers=0 project=experiments name=phone_auto exist_ok=True
python src/detection/eval_phone_auto.py experiments/phone_auto/weights/best.pt
```

Requires the private webcam images and the optional dependencies in `requirements-dev.txt`.

## 10. Configuration and model weights

There are no environment variables or configuration files; paths are command-line options with defaults.

| Item | Default location | Used by |
|---|---|---|
| Module B model | `experiments/gaze_clf3_resid.joblib` | `pipeline.py --gaze-model`, `live_test.py --gaze-model`, dashboard selector |
| Older Module B model | `experiments/gaze_clf3_calib.joblib` | same options (needs calibration) |
| COCO phone detector | `yolov8n.pt` (downloaded automatically by Ultralytics) | pipeline `--coco-weights`, dashboard |
| Classroom YOLO weights | `experiments/full_ft/weights/best.pt` (also `frozen`, `no_aug`) | `pipeline.py --yolo-weights` with `--phone-source yolo`, `eval_yolo.py` |
| Webcam phone model | `experiments/phone_auto/weights/best.pt` | `pipeline.py --phone-model`, dashboard selector |
| Split files | `data/splits/` | training and evaluation scripts |

**Missing files:** `yolov8n.pt` is downloaded on first use. If `experiments/phone_auto/weights/best.pt` is missing, choose the COCO detector or train the model as described above. Datasets are not included: the classroom dataset must be downloaded from its Roboflow Universe page (see `data/README.md`), and the webcam images are private. Scripts that need them are marked above.

## 11. Results and visualizations

- Result tables are in `reports/` (`yolo_test_results.csv`, `yolo_webcam_domain_gap.csv`, `module_b3_*.csv`, `hold_sweep.csv`) and recorded live sessions in `reports/pipeline/`.
- Ultralytics training curves, confusion matrices and result plots for each YOLO run are in `experiments/<run>/`.
- `python src/detection/error_analysis.py yolo` writes per-model confusion matrices (PNG and CSV), a per-class precision/recall/F1 table and sheets of `using_phone` false positives and false negatives to `reports/error_analysis/yolo/`; `error_analysis.py gaze` does the same for Module B. Sheets that show faces are written to `reports/error_analysis/webcam_private/` and are not committed.

## 12. Privacy and ethics

- Video is processed locally. The dashboard and `live_test.py` do not write data on their own; the dashboard only offers download buttons for a session report that contains no images.
- The webcam dataset was recorded with consent and is not published. Images that show people are excluded from the repository.
- The system measures visible behavior, not attention or understanding (looking away can be thinking). It is intended as a self-study aid, not for monitoring or grading other people.

## 13. Limitations and future improvements

**Limitations**

- Few participants (8), one person per validation and test split, and a single user in the live evaluation, who is also in the training data of the final model.
- One calibrated user per session; another person in front of the camera is judged against the first person's baseline until recalibration. MediaPipe follows one face.
- Module B depends on camera position, distance and lighting; the residual gaze features are supported by one head-moving test person and lowered macro-F1 on the test participant p06.
- The COCO phone class misses many frames for some people (10 of 41 for p04) and can fire on small objects; the webcam phone model is evaluated only on static images of two participants with automatic training labels.
- Rare frames have extreme pose values (pose flips or landmark errors); smoothing hides them.
- Fairness (glasses, headscarves, lighting, skin tone) has not been measured.
- Code comments, docstrings and some command-line help texts are partly written in Arabic.

**Future improvements**

- Finish the live comparison between COCO and the webcam phone model (pen, glasses, empty hand, phone near the face and ear) and decide whether to change the default.
- Record more participants, especially people who move their head, with `looking_away` and `head_down` examples, and repeat the leave-one-person-out and live evaluations.
- Complete the error analysis with example images and measure fairness and robustness.
- Rerun the "no augmentation" YOLO ablation without any augmentation.
- Optional ideas already prototyped but untested: slow baseline-drift correction (`--adapt`), per-behavior hold times, several faces in the frame.
- Translate remaining Arabic comments and help texts to English.

## 14. Team and contributions

The system is organized in three modules plus data and evaluation tooling (Module A: phone detection; Module B: gaze and head pose; Module C: temporal analysis and dashboard; data preparation and evaluation). Contributor names and the ownership of each part are **not recorded in this repository**; add them here.

## 15. License and acknowledgments

No license file is included in this repository, so no open-source license is granted. Datasets and pretrained weights keep their own licenses.

Acknowledgments: [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8, YOLO-World), [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Face Mesh), [OpenCV](https://opencv.org/), [scikit-learn](https://scikit-learn.org/), [Streamlit](https://streamlit.io/), [Roboflow Universe](https://universe.roboflow.com/) (classroom-behavior dataset; see `data/README.md`), and the COCO dataset for the pretrained `cell phone` class.
