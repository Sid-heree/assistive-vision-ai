# Assistive Vision AI

A real-time computer vision system that describes the surroundings aloud for visually impaired users. It detects objects, estimates how far away they are, reads signs, tracks movement over time, ranks everything by risk, and speaks only what matters.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![YOLO](https://img.shields.io/badge/YOLO-11n-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-Ultralytics-red)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![Status](https://img.shields.io/badge/status-v1.0%20prototype-yellow)

> **Experimental prototype. Not a safety-critical navigation device.**
> A missed obstacle or an incorrect depth estimate can be dangerous. This system gives
> relative estimates, not guarantees, and must not be used as a sole means of navigation.

---

## Table of Contents
1. [The Problem](#the-problem)
2. [The Solution](#the-solution)
3. [Demo](#demo)
4. [Features](#features)
5. [System Architecture](#system-architecture)
6. [Tech Stack](#tech-stack)
7. [Project Structure](#project-structure)
8. [How Each Module Works](#how-each-module-works)
9. [Custom Model: Stairs Detector](#custom-model-stairs-detector)
10. [Performance and Benchmarks](#performance-and-benchmarks)
11. [Installation](#installation)
12. [Usage](#usage)
13. [Configuration](#configuration)
14. [Testing](#testing)
15. [Known Limitations](#known-limitations)
16. [Challenges Solved](#challenges-solved)
17. [Future Work](#future-work)
18. [Acknowledgements and Licenses](#acknowledgements-and-licenses)

---

## The Problem

Navigating unfamiliar spaces is hard without sight. Existing tools have gaps:

- Basic object detectors only list objects ("chair, person, bottle") with no sense of where they are or which ones matter.
- Constant narration overwhelms the user. Hearing every object every second is noise, not help.
- Hazards like stairs are not part of standard detection datasets (COCO's 80 classes do not include them), so generic models never warn about them.
- Dedicated hardware such as LiDAR or smart canes is expensive and not widely accessible.

## The Solution

Assistive Vision AI runs on an ordinary webcam and turns raw detections into prioritized, spoken guidance:

> "Warning, person approaching ahead. There is a chair on your left. Warning, sign reads 'EXIT' on your right."

Instead of just detecting objects, it reasons about position (left / center / right), distance (very near to far), motion (approaching / receding), and risk (high / medium / low). Urgent warnings are spoken immediately, and routine narration is spoken sparingly.

---

## Demo

### 1. Live detection with depth, position, and motion
![Live detection](assets/demo_detection.gif)

### 2. Custom stairs detector
![Stairs detection](assets/demo_stairs.gif)

### 3. Risk scoring
![Risk detection](assets/demo_risk_detection.gif)

The system also speaks each warning aloud. Audio is not captured in these GIFs.

---

## Features

| Feature | Description |
|---|---|
| Object detection | 80 everyday classes via YOLO11n |
| Custom hazard detection | Stairs detector fine-tuned with transfer learning |
| Object tracking | Persistent IDs across frames (ByteTrack) |
| Depth estimation | Near / medium / far per object (Depth Anything V2) |
| Text reading (OCR) | Reads signs like "EXIT" or "STOP" (EasyOCR) |
| Spatial reasoning | Left / center / right and upper / middle / lower zones |
| Motion analysis | Detects approaching vs receding objects |
| Risk engine | Rule-based high / medium / low scoring |
| Voice output | Non-blocking TTS with rate limiting and urgent interrupts |
| Two interfaces | OpenCV window and Streamlit web demo |
| Benchmark tool | Measures per-stage latency under different conditions |
| Unit tests | pytest suite for the core logic |

---

## System Architecture

```
                      CAMERA
                          |
                          v
                  Frame Processing
                          |
      +----------+--------+--------+----------+
      v          v                 v          v
 YOLO11n     YOLO11n          Depth Anything  EasyOCR
 (COCO)      (stairs, custom)     V2            |
      |          |                 |            v
      +----+-----+                 |          Text
           v                       |            |
   Objects + Track IDs             |            |
           |                       v            |
           +-------------->    Distance         |
                                   |            |
                                   v            |
                         Spatial Reasoning <----+
                                   |
                                   v
                    Track History (motion + smoothing)
                                   |
                                   v
                         Priority / Risk Engine
                                   |
                                   v
                            Scene Analyzer
                                   |
                                   v
                           Text-to-Speech
                                   |
                                   v
                                 USER
```

Every stage enriches one plain `Detection` object (position, then distance, then track ID, then motion, then risk). Because of this, adding the custom stairs model required no changes to the fusion or risk logic. Its detections flow through the same pipeline as everything else.

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Detection / Tracking | Ultralytics YOLO11, ByteTrack |
| Depth | Depth Anything V2 (Small) via Hugging Face Transformers |
| OCR | EasyOCR |
| Deep learning framework | PyTorch |
| Computer vision | OpenCV, NumPy |
| Voice | pyttsx3, pywin32 (Windows SAPI5) |
| Interface | Streamlit, OpenCV window |
| Config | PyYAML |
| Testing | pytest |
| Training | Google Colab (T4 GPU), Roboflow dataset |
| Version control | Git / GitHub |

---

## Project Structure

```
assistive-vision-ai/
|
|-- app/
|   |-- camera/            # Webcam / video source wrapper
|   |   `-- camera.py
|   |-- detection/         # YOLO detection + tracking (supports multiple models)
|   |   `-- detector.py
|   |-- depth/             # Monocular depth estimation + robust sampling
|   |   |-- depth_estimator.py
|   |   `-- sampler.py
|   |-- ocr/               # Text recognition with noise filtering
|   |   `-- ocr_reader.py
|   |-- tracking/          # Per-track history: motion + position smoothing
|   |   `-- history.py
|   |-- scene/             # Reasoning layer
|   |   |-- spatial.py     #   left / center / right zones
|   |   |-- priority.py    #   risk scoring rules
|   |   `-- analyzer.py    #   scene -> spoken sentence
|   |-- voice/             # Non-blocking, rate-limited text-to-speech
|   |   `-- speaker.py
|   |-- interface/         # Streamlit demo
|   |   `-- streamlit_app.py
|   |-- core/              # Shared data types and constants
|   |   |-- types.py       #   Detection, TextDetection, Scene
|   |   `-- constants.py   #   depth buckets, danger classes, safety keywords
|   |-- utils/             # Drawing and timing helpers
|   |   |-- visualize.py
|   |   `-- timer.py
|   |-- benchmark.py       # Latency benchmarking tool
|   `-- main.py            # CLI entry point (OpenCV window)
|
|-- models/
|   `-- custom/            # Custom weights (not tracked in git)
|       `-- stairs_v1.pt
|-- assets/                # Demo GIFs and evaluation plots used in this README
|-- notebooks/             # Experiments
|-- tests/                 # pytest unit tests
|-- config.yaml            # All tunable settings
|-- eval_data.yaml         # Dataset paths for local evaluation
|-- evaluate_stairs.py     # Evaluates the stairs model on val and test splits
|-- benchmark_results.md   # Generated latency table
|-- requirements.txt
`-- README.md
```

---

## How Each Module Works

**Camera.** A generator-based OpenCV wrapper that yields frames and always releases the device, even if the program crashes.

**Detection and tracking.** YOLO11n returns bounding boxes, classes, and confidences. Ultralytics' ByteTrack assigns persistent IDs. Two detectors run side by side (COCO and custom), with a track-ID offset on the second one to prevent ID collisions.

**Spatial reasoning.** Box centers are normalized to the range 0 to 1, so the rules work at any resolution. Horizontal zones are left (below 0.33), center, and right (above 0.66). Vertical zones separate overhead objects from floor-level hazards.

**Depth estimation.** Depth Anything V2 produces a per-pixel relative depth map. For each object, depth is sampled as the median of a small patch at the object's ground point (bottom-center of its box), which is robust against noisy pixels and background bleed-through. The value is bucketed into `very_near`, `near`, `medium`, and `far`.

**OCR.** EasyOCR reads text, and results are filtered by confidence, minimum length, and an alphanumeric check. Safety keywords (EXIT, STOP, DANGER, and so on) are flagged high priority.

**Track history.** Keeps a rolling window per tracked object to compute motion (approaching, receding, stationary) and to smooth position by majority vote, which removes zone-boundary flicker.

**Priority engine.** Transparent if/then rules, for example: very near and center means high; a danger class (vehicle, stairs) that is near means high; approaching and near means high. The rules are hand-written on purpose so every warning can be explained and tuned.

**Scene analyzer.** Builds the sentence: warnings first, grouped routine narration ("2 chairs on your left"), then signage.

**Voice.** `pyttsx3` runs in a background thread so video never freezes. Routine speech uses a 4 second repeat cooldown. Urgent warnings use a shorter cooldown and clear stale queued speech, so the user hears the current situation rather than a backlog.

---

## Custom Model: Stairs Detector

Standard YOLO (COCO) has no stairs class, so a custom model was trained.

| Item | Detail |
|---|---|
| Base model | YOLO11n (COCO pretrained weights) |
| Method | Transfer learning / fine-tuning |
| Dataset | Roboflow Universe, single class `stairs` (CC BY 4.0) |
| Split | Train / Validation (78 images) / Test (39 images) |
| Training | Up to 100 epochs, early stopping (patience 20), image size 640, batch 16 |
| Hardware | Google Colab, Tesla T4 GPU |

### Results: validation vs test

| Metric | Validation (78 images, 83 instances) | Test (39 images, 41 instances) |
|---|---|---|
| mAP@50 | 0.897 | 0.936 |
| mAP@50-95 | 0.625 | 0.681 |
| Precision | 0.804 | 0.955 |
| Recall | 0.840 | 0.854 |

| Metric | Meaning |
|---|---|
| mAP@50 | Finds and correctly boxes stairs about 90% of the time at 50% overlap |
| mAP@50-95 | Average over stricter overlap thresholds; boxes are good but not pixel-perfect |
| Precision | Share of "stairs" detections that are real stairs |
| Recall | Share of real stairs that are found |

The test split was never used for training or early stopping. It is small, so individual hits and misses shift the scores noticeably. Recall stays near 0.85 on both splits, meaning roughly 1 in 7 staircases can still be missed.

Inference speed per image: about 8.2 ms on the Colab T4 GPU, and about 56 to 60 ms on a laptop CPU (Intel Core i5-12500H).

### Evaluation plots (test split)

| Confusion matrix | Precision-Recall curve |
|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![PR curve](assets/PR_curve.png) |

### Sample predictions (test split)
![Test predictions](assets/val_batch0_pred.jpg)

To reproduce these numbers locally, point `eval_data.yaml` at your copy of the dataset and run:

```bash
python evaluate_stairs.py
```

---

## Performance and Benchmarks

Measured with `python -m app.benchmark`. The benchmark runs every stage on every frame (no frame skipping) to report the true per-stage cost.

**Test machine:** Intel Core i5-12500H (12th Gen), CPU only, no GPU, Windows.

| Condition | Frames | YOLO (ms) | Depth (ms) | OCR (ms) | Scene (ms) | Total (ms) | FPS |
|---|---|---|---|---|---|---|---|
| Daylight, indoor | 60 | - | - | - | - | - | - |
| Low light, indoor | 60 | - | - | - | - | - | - |
| Multiple objects | 60 | - | - | - | - | - | - |

Notes:
- The benchmark script currently loads only the COCO detector, so the YOLO column excludes the custom stairs model.
- The logic layers (spatial, priority, scene) cost well under 1 ms. The neural networks dominate latency.
- In the live app, depth runs every 3rd frame and OCR every 10th to keep FPS usable on CPU. Observed live FPS with both detectors running was roughly 2 to 9 on this machine.

---

## Installation

Prerequisites: Python 3.9 to 3.12, a webcam, and Git. A GPU is optional.

```bash
# 1. Clone
git clone https://github.com/Sid-heree/assistive-vision-ai.git
cd assistive-vision-ai

# 2. Create and activate the environment
python -m venv ai-vision
# Windows:
.\ai-vision\Scripts\activate
# macOS / Linux:
source ai-vision/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

Custom model weights: place `stairs_v1.pt` in `models/custom/`. Weights are not stored in git. To run without the custom model, set `custom_detection.enabled: false` in `config.yaml`.

Windows notes:
- If `cv2.imshow` fails, make sure only `opencv-python` is installed (not `opencv-python-headless`).
- Text-to-speech uses Windows SAPI5 through `pywin32`.

---

## Usage

CLI pipeline (OpenCV window, press `q` to quit):
```bash
python -m app.main
```

Streamlit web demo:
```bash
streamlit run app/interface/streamlit_app.py
```

Benchmark:
```bash
python -m app.benchmark --condition "daylight_indoor" --frames 60
```

Run commands from the project root. Use `python -m app.main`, not `python app/main.py`.

---

## Configuration

All behavior is controlled from `config.yaml`:

| Section | Key settings |
|---|---|
| `camera` | source index or video path, resolution |
| `detection` | COCO model, confidence threshold, device |
| `custom_detection` | enable/disable, weights path, confidence |
| `spatial` | zone boundaries |
| `depth` | model, frame-skip interval, downscale width |
| `ocr` | languages, confidence, frame-skip interval |
| `voice` | rate, volume, repeat and urgent cooldowns, queue size |
| `scene` | max objects/texts spoken, "near" labels |
| `tracking` | tracker type, history length, approach threshold |

Risk rules live in `app/scene/priority.py`. Danger classes and safety keywords live in `app/core/constants.py`.

---

## Testing

```bash
python -m pytest -q
```

The suite covers spatial zoning (including resolution independence), depth sampling edge cases, OCR filtering rules, priority scoring, scene description, track-history motion logic, and speaker rate limiting.

---

## Known Limitations

- Depth is relative, not metric: near / medium / far only, not meters.
- The stairs detector (v1) reaches recall of about 0.84 to 0.85 and precision of 0.80 (validation) to 0.95 (test). It can miss stairs at unusual angles or under occlusion, and can produce false alarms. The test set is small (41 instances), so treat the exact figures as approximate.
- On CPU, two YOLO models plus depth plus OCR give modest FPS. Depth and OCR use frame skipping, so they can lag slightly on fast movement.
- Risk rules are hand-written heuristics, not learned behavior, and need tuning per environment.
- Motion is reported only after about 4 frames of tracking.
- Hazard coverage is limited: doors, curbs, potholes, and crosswalks are not detected.
- The system has not been tested with visually impaired users or in uncontrolled outdoor environments.

---

## Challenges Solved

| Problem | Solution |
|---|---|
| Zone labels flickering at boundaries | Majority-vote position smoothing over tracked history |
| Depth noise from single pixels | Median over a ground-point patch |
| Video freezing during speech | Background TTS thread with a queue |
| TTS going silent after one sentence (Windows) | Fresh SAPI engine per utterance plus COM initialization |
| Endless repeated warnings and audio backlog | Separate urgent cooldown and clearing the stale queue |
| Track ID collisions between two detectors | Track-ID offset for the secondary model |
| Windows zip with backslash paths breaking Colab extraction | Manual extraction converting `\` to `/` |

---

## Future Work

- Train additional hazards (door, pothole, curb, crosswalk) as one combined multi-class model to keep per-frame latency low.
- Replace relative depth with metric depth (calibration or a metric depth model).
- Run models on GPU / ONNX / TensorRT for real-time speed, and port to mobile or wearable hardware.
- Add a Vision-Language Model for context-aware descriptions ("approaching a staircase, handrail on the right").
- Expand the stairs dataset with own footage (varied lighting, angles, occlusion) to raise recall.
- Run user testing and gather accessibility feedback.

---

## Acknowledgements and Licenses

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- Stairs dataset: *stair-x1rgs* by `class-obuqr` on [Roboflow Universe](https://universe.roboflow.com/class-obuqr/stair-x1rgs/dataset/1), licensed CC BY 4.0
- Streamlit, OpenCV, PyTorch, Hugging Face Transformers, pyttsx3

Project license: add a `LICENSE` file of your choice (MIT is common for portfolios). Ultralytics YOLO is AGPL-3.0, so check its terms if you ever distribute this commercially.

---

## Author

**Siddh Patel** - [GitHub](https://github.com/Sid-heree)

Built as a 7-day roadmap project, followed by a custom model phase.