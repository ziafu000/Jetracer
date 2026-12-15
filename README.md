# JetRacer - Autonomous Line Following & Obstacle Avoidance

AI-powered autonomous vehicle system for Jetson Nano platform with computer vision-based line following and YOLO-based obstacle detection.

## 🎯 Overview

JetRacer is an autonomous racing car project that combines:
- **Line Following**: HSV-based color detection for track navigation
- **Obstacle Avoidance**: YOLOv5/v8 object detection with intelligent evasion logic
- **Motor Control**: Smooth steering and throttle control via NvidiaRacecar API
- **Real-time Processing**: Jetson Nano CSI camera with hardware acceleration

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│              CSI Camera Input                    │
│         (nvarguscamerasrc pipeline)              │
└──────────────────┬──────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
   ┌────▼─────┐        ┌─────▼──────┐
   │   Line   │        │  Obstacle  │
   │ Detection│        │ Detection  │
   │ (OpenCV) │        │   (YOLO)   │
   └────┬─────┘        └─────┬──────┘
        │                    │
        └──────────┬─────────┘
                   │
            ┌──────▼────────┐
            │ Decision Logic │
            │  (Gap Analysis)│
            └──────┬─────────┘
                   │
            ┌──────▼────────┐
            │ Motor Control  │
            │ (NvidiaRacecar)│
            └───────────────┘
```

## 📁 Project Structure

```
Jetracer/
├── Detect_line.py           # Standalone line detection demo
├── final.py                 # Pure line following implementation
├── run_car.py              # YOLOv8 + line following (production)
├── run&detect.py           # YOLOv5 + line following (legacy)
└── jetson_obstacle_avoidance/
    └── jetson_obstacle_avoidance/
        ├── train_yolo.py    # YOLOv5 training script
        ├── dataset/         # Training datasets
        │   ├── Black_line.v2i.yolov5pytorch/
        │   └── My_First_Project.v1i.yolov5pytorch/
        └── yolov5/          # YOLOv5 submodule
```

## 🚀 Quick Start

### Prerequisites

```bash
# Jetson Nano with JetPack 4.6+
# Python 3.8+
# NVIDIA CSI Camera

pip install opencv-python numpy torch ultralytics
pip install jetracer  # NVIDIA JetRacer library
```

### Running the Car

**Option 1: Production (YOLOv8)**
```bash
python run_car.py --model runs/detect/obstacle-detector/weights/best.pt --use-csi
```

**Option 2: Line Following Only**
```bash
python final.py
```

**Option 3: Legacy (YOLOv5)**
```bash
python run&detect.py
```

### Emergency Controls

- **Q**: Quit program
- **Space**: Emergency stop (throttle = 0)

## 🧠 Core Components

### 1. Line Detection
- **Method**: HSV color space thresholding
- **Target**: Black lines (H: 0-180, S: 0-255, V: 0-106)
- **Processing**: Gaussian blur → Binary threshold → Contour detection
- **ROI**: Lower 2/3 of frame (reduces false positives)

### 2. Obstacle Detection
- **Model**: YOLOv5s/YOLOv8 trained on custom obstacle dataset
- **Confidence**: 0.45 threshold
- **Classes**: Single class 'obstacle'
- **Inference**: Real-time on Jetson Nano

### 3. Decision Logic
- **Gap Analysis**: Computes left/right gaps between obstacle and track edges
- **Actions**: `go` | `evade_left` | `evade_right` | `stop`
- **Thresholds**:
  - `MIN_PASSABLE_RATIO = 0.12` (12% of track width)
  - `TOO_LARGE_RATIO = 0.7` (70% obstruction → stop)

### 4. Motor Control
- **Platform**: NVIDIA JetRacer with `jetracer.nvidia_racecar`
- **Steering**: Proportional control with smoothing (α = 0.7)
- **Throttle**: Adaptive (0.2 normal, 0.15 evasion)
- **Gains**: `steering_gain = -1.0`, `throttle_gain = 0.3`

## 📊 Training Custom Models

```bash
cd jetson_obstacle_avoidance/jetson_obstacle_avoidance
python train_yolo.py
```

Training parameters:
- Image size: 416×416
- Batch size: 5 (optimized for 16GB RAM)
- Epochs: 50
- Workers: 4
- Device: CPU (Jetson compatible)

## 🎛️ Configuration

### Camera Pipeline (CSI)
```python
captu... (truncated)
---

## Deployment & Runtime Troubleshooting (YOLOv8 vs. Legacy Jetson YOLOv5)

A key engineering lesson during Samsung Innovation Campus occurred when migrating our vision pipeline from a Windows development laptop onto the shared NVIDIA Jetson Nano robot:

- **Symptom:** OpenCV HSV lane following worked, but YOLO obstacle detection repeatedly failed or produced broken runtime outputs on the car even though the model weights and scripts ran cleanly on Windows.
- **Root Cause:** Our development script (`run_car.py`) targeted **YOLOv8**, whereas the pre-installed Ubuntu / JetPack image on the reused Jetson Nano still carried **legacy YOLOv5 dependencies and Python packages** from prior cohorts (`run&detect.py` / `yolov5`).
- **Resolution:** Stopped tuning detection thresholds blindly, audited the Jetson OS/Python environment and package versions end to end, and aligned the runtime dependencies with the target deployment stack to restore reliable lane navigation and obstacle handling.
