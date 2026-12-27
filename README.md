# 🧑‍🦯 Assistive Vision AI

**A real-time computer vision system that describes the surroundings aloud for visually impaired users.**

It detects objects, estimates how far away they are, reads signs, tracks movement over time, ranks everything by risk, and speaks only what matters.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![YOLO](https://img.shields.io/badge/YOLO-11n-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-Ultralytics-red)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![Status](https://img.shields.io/badge/status-v1.0%20prototype-yellow)

> ⚠️ **Experimental prototype. Not a safety-critical navigation device.**
> A missed obstacle or an incorrect depth estimate can be dangerous. This system gives
> relative estimates, not guarantees, and must not be used as a sole means of navigation.

---

## 📌 Table of Contents
1. [The Problem](#-the-problem)
2. [The Solution](#-the-solution)
3. [Demo](#-demo)
4. [Features](#-features)
5. [System Architecture](#-system-architecture)
6. [Tech Stack](#-tech-stack)
7. [Project Structure](#-project-structure)
8. [How Each Module Works](#-how-each-module-works)
9. [Custom Model: Stairs Detector](#-custom-model-stairs-detector)
10. [Performance & Benchmarks](#-performance--benchmarks)
11. [Installation](#-installation)
12. [Usage](#-usage)
13. [Configuration](#-configuration)
14. [Testing](#-testing)
15. [Known Limitations](#-known-limitations)
16. [Challenges Solved](#-challenges-solved)
17. [Future Work](#-future-work)
18. [Acknowledgements & Licenses](#-acknowledgements--licenses)

---

## 🎯 The Problem

Navigating unfamiliar spaces is hard without sight. Existing assistive tools have gaps:

- **Basic object detectors** only list objects ("chair, person, bottle") with no sense of *where* they are or *which matter*.
- **Constant narration overwhelms** the user. Hearing every object every second is noise, not help.
- **Hazards like stairs** are not part of standard detection datasets (COCO's 80 classes don't include them), so generic models never warn about them.
- **Dedicated hardware** (LiDAR, smart canes) is expensive and not widely accessible.

## 💡 The Solution

Assistive Vision AI runs on an ordinary webcam and turns raw detections into **prioritized, spoken guidance**:

> *"Warning, person approaching ahead. There is a chair on your left. Warning, sign reads 'EXIT' on your right."*

Instead of just detecting objects, it reasons about **position** (left / center / right), **distance** (very near → far), **motion** (approaching / receding), and **risk** (high / medium / low). It speaks urgent warnings immediately and routine narration sparingly.

---

## 🎬 Demo

> 📸 *Replace the placeholders below with your own screenshots / GIF (put them in `assets/`).*

### 1. Live detection with spatial zones, depth, and risk
![Live detection](assets/demo_detection.png)
*Objects boxed with track ID, position, depth bucket, and risk level. Red = high risk.*

### 2. Custom stairs detection
![Stairs detection](assets/demo_stairs.png)
*The custom-trained model detects stairs, which standard YOLO cannot.*

### 3. Streamlit interface with scene panel
![Streamlit UI](assets/demo_streamlit.png)
*Live video on the left, structured scene description and last spoken sentence on the right.*

### Video / GIF (optional)
![Demo GIF](assets/demo.gif)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎯 **Object detection** | 80 everyday classes via YOLO11n |
| 🪜 **Custom hazard detection** | Stairs detector fine-tuned by transfer learning |
| 🔢 **Object tracking** | Persistent IDs across frames (ByteTrack) |
| 📏 **Depth estimation** | Near / medium / far per object (Depth Anything V2) |
| 📝 **Text reading (OCR)** | Reads signs like "EXIT" or "STOP" (EasyOCR) |
| 🧭 **Spatial reasoning** | Left / center / right and upper / middle / lower zones |
| 🏃 **Motion analysis** | Detects approaching vs receding objects |
| 🚨 **Risk engine** | Rule-based high / medium / low scoring |
| 🔊 **Smart voice output** | Non-blocking TTS with rate limiting and urgent interrupts |
| 🖥️ **Two interfaces** | OpenCV window and Streamlit web demo |
| ⏱️ **Benchmark tool** | Measures per-stage latency under different conditions |
| ✅ **Unit tests** | pytest suite for the core logic |

---

## 🏗️ System Architecture

```
                      📷 CAMERA
                          │
                          ▼
                  Frame Processing
                          │
      ┌──────────┬────────┴────────┬──────────┐
      ▼          ▼                 ▼          ▼
 YOLO11n     YOLO11n           Depth Anything  EasyOCR
 (COCO)      (stairs, custom)      V2           │
      │          │                 │           ▼
      └────┬─────┘                 │          Text
           ▼                       │           │
       Objects + Track IDs         │           │
           │                       ▼           │
           └──────────────►  Distance          │
                                   │           │
                                   ▼           │
                         Spatial Reasoning ◄───┘
                                   │
                                   ▼
                    Track History (motion + smoothing)
                                   │
                                   ▼
                         Priority / Risk Engine
                                   │
                                   ▼
                            Scene Analyzer
                                   │
                                   ▼
                                🔊 TTS
                                   │
                                   ▼
                                 USER
```

**Key design idea:** every stage enriches one plain `Detection` object (position → distance → track ID → motion → risk). Because of this, adding the custom stairs model required no changes to the fusion or risk logic. Its detections flow through the same pipeline as everything else.

---

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| **Language** | Python 3.11 |
| **Detection / Tracking** | Ultralytics YOLO11, ByteTrack |
| **Depth** | Depth Anything V2 (Small) via Hugging Face Transformers |
| **OCR** | EasyOCR |
| **Deep learning framework** | PyTorch |
| **Computer vision** | OpenCV, NumPy |
| **Voice** | pyttsx3, pywin32 (Windows SAPI5) |
| **Interface** | Streamlit, OpenCV window |
| **Config** | PyYAML |
| **Testing** | pytest |
| **Training** | Google Colab (T4 GPU), Roboflow dataset |
| **Version control** | Git / GitHub |

---

## 📁 Project Structure

```
assistive-vision-ai/
│
├── app/
│   ├── camera/            # Webcam / video source wrapper
│   │   └── camera.py
│   ├── detection/         # YOLO detection + tracking (supports multiple models)
│   │   └── detector.py
│   ├── depth/             # Monocular depth estimation + robust sampling
│   │   ├── depth_estimator.py
│   │   └── sampler.py
│   ├── ocr/               # Text recognition with noise filtering
│   │   └── ocr_reader.py
│   ├── tracking/          # Per-track history: motion + position smoothing
│   │   └── history.py
│   ├── scene/             # Reasoning layer
│   │   ├── spatial.py     #   left / center / right zones
│   │   ├── priority.py    #   risk scoring rules
│   │   └── analyzer.py    #   scene -> spoken sentence
│   ├── voice/             # Non-blocking, rate-limited text-to-speech
│   │   └── speaker.py
│   ├── interface/         # Streamlit demo
│   │   └── streamlit_app.py
│   ├── core/              # Shared data types and constants
│   │   ├── types.py       #   Detection, TextDetection, Scene
│   │   └── constants.py   #   depth buckets, danger classes, safety keywords
│   ├── utils/             # Drawing and timing helpers
│   │   ├── visualize.py
│   │   └── timer.py
│   ├── benchmark.py       # Latency benchmarking tool
│   └── main.py            # CLI entry point (OpenCV window)
│
├── models/
│   └── custom/            # Custom weights (not tracked in git)
│       └── stairs_v1.pt
├── assets/                # Screenshots and demo media for this README
├── notebooks/             # Experiments
├── tests/                 # pytest unit tests
├── config.yaml            # All tunable settings
├── benchmark_results.md   # Generated latency table
├── requirements.txt
└── README.md
```

---

## ⚙️ How Each Module Works

**Camera.** A generator-based OpenCV wrapper that yields frames and always releases the device, even on a crash.

**Detection & tracking.** YOLO11n returns bounding boxes, classes, and confidences. Ultralytics' ByteTrack assigns persistent IDs. Two detectors can run side by side (COCO and custom), with track-ID offsets to prevent collisions.

**Spatial reasoning.** Box centers are normalized to 0–1 so rules work at any resolution. Horizontal zones are left (<0.33), center, and right (>0.66). Vertical zones separate overhead objects from floor-level hazards.

**Depth estimation.** Depth Anything V2 produces a per-pixel *relative* depth map. For each object, the depth is sampled with a **median over a small patch at the object's ground point** (bottom-center of the box), which is robust against noisy pixels and background bleed-through. The value is bucketed into `very_near / near / medium / far`.

**OCR.** EasyOCR reads text and filters noise by confidence, minimum length, and an alphanumeric check. Safety keywords (EXIT, STOP, DANGER, ...) are flagged high priority.

**Track history.** Keeps a rolling window per tracked object to compute **motion** (approaching / receding / stationary) and to **smooth position** by majority vote, which fixes zone-boundary flicker.

**Priority engine.** Transparent if/then rules, for example: very near + center → high; danger class (vehicle, stairs) + near → high; approaching + near → high. Hand-written on purpose, so every warning can be explained and tuned.

**Scene analyzer.** Builds the sentence: warnings first, grouped routine narration ("2 chairs on your left"), then signage.

**Voice.** `pyttsx3` runs in a background thread so video never freezes. Routine speech uses a 4 s repeat cooldown. Urgent warnings use a shorter cooldown and clear stale queued speech so the user hears the *current* situation, not a backlog.

---

## 🪜 Custom Model: Stairs Detector

Standard YOLO (COCO) has **no stairs class**, so a custom model was trained.

| Item | Detail |
|---|---|
| **Base model** | YOLO11n (COCO pretrained weights) |
| **Method** | Transfer learning / fine-tuning |
| **Dataset** | Roboflow Universe, single class `stairs` (CC BY 4.0) |
| **Split** | Train / Validation / Test |
| **Training** | 100 epochs max, early stopping (patience 20), imgsz 640, batch 16 |
| **Hardware** | Google Colab, Tesla T4 GPU |

### Results (validation set: 78 images, 83 instances)

| Metric | Score | Meaning |
|---|---|---|
| **mAP@50** | **0.897** | Finds and correctly boxes stairs ~90% of the time at 50% overlap |
| **mAP@50-95** | **0.625** | Average over stricter overlap thresholds; boxes are good, not pixel-perfect |
| **Precision** | **0.804** | ~80% of "stairs" detections are real stairs |
| **Recall** | **0.840** | ~84% of real stairs are found (roughly 1 in 6 missed) |
| **Inference speed** | ~8.2 ms / image | Measured on the Colab T4 GPU |

### Training curves & evaluation plots

> 📸 *After training, download these from `/content/runs/stairs_v1/` in Colab and place them in `assets/`.*

| Training curves | Confusion matrix | Precision-Recall curve |
|---|---|---|
| ![Results](assets/results.png) | ![Confusion matrix](assets/confusion_matrix.png) | ![PR curve](assets/PR_curve.png) |

### Sample predictions
![Validation predictions](assets/val_batch_pred.png)

> **Honest note:** these figures are from the *validation* split. For a fully unbiased number, evaluate on the held-out test split with `model.val(split="test")` and report it here.

---

## 📊 Performance & Benchmarks

Measured with `python -m app.benchmark`. The benchmark runs every stage on every frame (no frame skipping) to report true per-stage cost.

> ✏️ *Paste your own numbers from `benchmark_results.md` below, and note your hardware.*

**Test machine:** `<CPU model>`, `<RAM>`, no GPU, Windows `<version>`

| Condition | Frames | YOLO (ms) | Depth (ms) | OCR (ms) | Scene (ms) | Total (ms) | FPS |
|---|---|---|---|---|---|---|---|
| Daylight, indoor | 60 | – | – | – | – | – | – |
| Low light, indoor | 60 | – | – | – | – | – | – |
| Crowded / multiple objects | 60 | – | – | – | – | – | – |
| Stairs in view | 60 | – | – | – | – | – | – |

**Takeaways to fill in after testing:**
- Slowest stage: `<e.g. OCR / depth>`
- Logic layers (spatial, priority, scene) cost well under 1 ms. Neural networks dominate latency.
- In the live app, depth runs every 3rd frame and OCR every 10th to keep FPS usable on CPU.

---

## 🚀 Installation

**Prerequisites:** Python 3.9–3.12, a webcam, Git. A GPU is optional.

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

**Custom model weights:** place `stairs_v1.pt` in `models/custom/`. Weights are not stored in git. To run without the custom model, set `custom_detection.enabled: false` in `config.yaml`.

**Windows notes**
- If `cv2.imshow` fails, make sure only `opencv-python` is installed (not `opencv-python-headless`).
- Text-to-speech uses Windows SAPI5 through `pywin32`.

---

## ▶️ Usage

**CLI pipeline (OpenCV window, press `q` to quit):**
```bash
python -m app.main
```

**Streamlit web demo:**
```bash
streamlit run app/interface/streamlit_app.py
```

**Benchmark:**
```bash
python -m app.benchmark --condition "daylight_indoor" --frames 60
```

> Run commands from the project root. Use `python -m app.main`, not `python app/main.py`.

---

## 🔧 Configuration

All behavior is controlled from `config.yaml`:

| Section | Key settings |
|---|---|
| `camera` | source index / video path, resolution |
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

## ✅ Testing

```bash
python -m pytest -q
```

Covers spatial zoning (including resolution independence), depth sampling edge cases, OCR filtering rules, priority scoring, scene description, track-history motion logic, and speaker rate limiting.

---

## ⚠️ Known Limitations

- **Depth is relative**, not metric: near / medium / far only, not meters.
- **Stairs detector (v1)** has recall 0.84 and precision 0.80. It can miss stairs at unusual angles or under occlusion, and can produce false alarms.
- **CPU performance:** two YOLO models plus depth plus OCR yields modest FPS without a GPU. Depth and OCR use frame skipping, so they can lag slightly on fast movement.
- **Hand-written risk rules** are heuristics, not learned behavior, and need tuning per environment.
- **Motion needs history:** approaching/receding is reported only after about 4 frames of tracking.
- **Limited hazard coverage:** doors, curbs, potholes, and crosswalks are not detected.
- **Not tested** with real visually impaired users or in uncontrolled outdoor environments.

---

## 🛠️ Challenges Solved

| Problem | Solution |
|---|---|
| Zone labels flickering at boundaries | Majority-vote position smoothing over tracked history |
| Depth noise from single pixels | Median over a ground-point patch |
| Video freezing during speech | Background TTS thread with a queue |
| TTS going silent after one sentence (Windows) | Fresh SAPI engine per utterance + COM initialization |
| Endless repeated warnings and audio backlog | Separate urgent cooldown + clearing stale queue |
| Track ID collisions between two detectors | Track-ID offset for the secondary model |
| Windows zip with backslash paths breaking Colab extraction | Manual extraction converting `\` to `/` |

---

## 🔮 Future Work

- Train additional hazards (door, pothole, curb, crosswalk) as **one combined multi-class model** to keep per-frame latency low.
- Replace relative depth with **metric depth** (calibration or a metric depth model).
- Run models on GPU / ONNX / TensorRT for real-time speed; port to mobile or wearable.
- Add a **Vision-Language Model** for context-aware descriptions ("approaching a staircase, handrail on the right").
- Expand the stairs dataset with own footage (varied lighting, angles, occlusion) to raise recall.
- User testing and accessibility feedback.

---

## 🙏 Acknowledgements & Licenses

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- Stairs dataset: *stair-x1rgs* by `class-obuqr` on [Roboflow Universe](https://universe.roboflow.com/class-obuqr/stair-x1rgs/dataset/1), licensed **CC BY 4.0**
- Streamlit, OpenCV, PyTorch, Hugging Face Transformers, pyttsx3

**Project license:** add a `LICENSE` file of your choice (MIT is common for portfolios). Note that Ultralytics YOLO is AGPL-3.0, so check its terms if you ever distribute this commercially.

---

## 👤 Author

**Siddh Patel**: [GitHub](https://github.com/Sid-heree)

*Built as a 7-day roadmap project, followed by a custom model phase.*
