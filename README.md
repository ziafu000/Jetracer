# JetRacer — Autonomous Line Following & Obstacle Avoidance

Student robotics project built during the **Samsung Innovation Campus (Artificial Intelligence Course 2024–2025; JetRacer capstone built Aug 2025, certificate issued Sep 2025)** on an **NVIDIA Jetson Nano** (4 GB RAM) JetRacer platform, combining OpenCV HSV lane following with YOLO-based obstacle detection.

> **Timeline note:** Source code, track test videos (`Aug 19, 2025`), capstone reports, and Roboflow track datasets (`image_20250811_*.jpg`) were captured and built in **August 2025** during Samsung Innovation Campus; repository documentation (`README.md`, `ARCHITECTURE.md`, `TRAINING.md`, `API.md`) was organized and clarified retroactively in **November–December 2026**.

## Live Track Demos (August 2025)

Click either preview below to watch the full 45-second HD video (`720p H.264 MP4`, compressed from original 4K `.MOV` captures recorded on August 19, 2025):

| Autonomous Track Run & Obstacle Avoidance (45s) | Live Jetson Nano Runtime (`nano-4gb-jp451` · `yolov5-6.2`, 46s) |
| :---: | :---: |
| [![Autonomous Track Run Preview](./docs/media/preview_1.gif)](./docs/media/jetracer_demo_1.mp4) | [![Jetson Nano Runtime Preview](./docs/media/preview_2.gif)](./docs/media/jetracer_demo_2.mp4) |
| [Watch Full HD MP4 (`jetracer_demo_1.mp4`)](./docs/media/jetracer_demo_1.mp4) | [Watch Full HD MP4 (`jetracer_demo_2.mp4`)](./docs/media/jetracer_demo_2.mp4) |

## Capstone Documentation (Samsung Innovation Campus)

All original team capstone deliverables (converted to browser-viewable PDFs where applicable):

| Document | Format | Description |
| :--- | :---: | :--- |
| [**Final Report**](./docs/capstone/Final_Report.pdf) | PDF | Complete Samsung Innovation Campus AI Capstone Final Report (problem statement, dataset, architecture, results) |
| [**Presentation Slides**](./docs/capstone/Presentation_Slides.pdf) | PDF | Capstone defense presentation deck (*JetRacer AI — Obstacle Avoidance Simulation*) |
| [**Action Plan**](./docs/capstone/Action_Plan.pdf) | PDF | Project milestones, testing plan, and team task breakdown |
| [**Work Breakdown Structure**](./docs/capstone/Work_Breakdown_Structure.xlsx) | XLSX | 4-week capstone schedule and task tracker |

## Overview

- **Lane Following (`final.py`, `Detect_line.py`):** OpenCV HSV thresholding on the lower ROI of the Jetson CSI camera stream (`nvarguscamerasrc`) with smoothed proportional steering (`NvidiaRacecar`).
- **Obstacle Detection on Jetson (`run&detect.py`):** Loads a custom **YOLOv5** checkpoint (`torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')`) alongside the HSV lane mask and applies gap-ratio evasion (`left`, `right`, or `stop`).
- **Earlier Windows Prototype (`run_car.py`):** Drafted during laptop development against Ultralytics **YOLOv8** (`from ultralytics import YOLO`); kept in the repository for reference alongside the Jetson-deployed YOLOv5 script.
- **Training Utility (`jetson_obstacle_avoidance/jetson_obstacle_avoidance/train_yolo.py`):** Wrapper script used on a Windows laptop (CPU, 16 GB RAM) to train YOLOv5s (`416×416`, batch size `5`, `50` epochs) against a local `ultralytics/yolov5` checkout (not vendored in this repository).

## Repository Structure

```text
Jetracer/
├── Detect_line.py           # Standalone OpenCV black-line contour test
├── final.py                 # OpenCV HSV lane following on Jetson CSI camera
├── run&detect.py            # Jetson runtime: HSV lane following + YOLOv5 obstacle avoidance
├── run_car.py               # Windows-drafted YOLOv8 prototype (not deployed on the Jetson Nano)
├── docs/
│   ├── capstone/            # Samsung Innovation Campus Final Report, Slides, Action Plan (PDF) & WBS
│   └── media/               # Aug 2025 Jetson Nano demo videos (MP4) and animated README previews (GIF)
└── jetson_obstacle_avoidance/
    └── jetson_obstacle_avoidance/
        ├── train_yolo.py    # Offline YOLOv5s CPU training helper (expects local yolov5/ checkout)
        └── dataset/         # Roboflow YOLOv5 datasets (Aug 2025 track captures)
            ├── Black_line.v2i.yolov5pytorch/
            ├── My_First_Project.v1i.yolov5pytorch/
            └── (plus sample coco128/ under datasets/)
```

## Hardware & Environment Split

Because model training and on-car deployment used two different machines, requirements differ by environment:

| Environment | Hardware / OS | Purpose |
|---|---|---|
| **Deployment (Robot)** | NVIDIA Jetson Nano (4 GB RAM), Ubuntu (JetPack 4.x legacy Python environment), CSI Camera | Runs `final.py` (HSV lane following) and `run&detect.py` (YOLOv5 via `torch.hub` + `jetracer`) |
| **Offline Training & Prototyping** | Windows development laptop (CPU, 16 GB RAM, Python 3.8+) | Runs `train_yolo.py` against a separate local `ultralytics/yolov5` clone and early `run_car.py` experiments |

### Running on Jetson Nano

1. **Line Following Only (`final.py`):**
   ```bash
   python3 final.py
   ```
2. **Line Following + YOLOv5 Obstacle Avoidance (`run&detect.py`):**
   Place the trained `best.pt` weights in the working directory with `ultralytics/yolov5` dependencies installed for the Jetson Python environment, then run:
   ```bash
   python3 "run&detect.py"
   ```

Emergency keys in `final.py`: press `Space` to zero throttle/steering, or `q` to quit.

## Core Pipeline Parameters

- **HSV Black-Line Mask (`final.py`, `run&detect.py`):** `H: 0–180`, `S: 0–255`, `V: 0–106` on the lower third of the frame (`h*2/3 : h`).
- **Steering & Throttle (`NvidiaRacecar`):** `steering_gain = -1.0`, `throttle_gain = 0.3`, exponential steering smoothing (`0.7 * prev + 0.3 * current`).
- **Obstacle Gap Decision (`run&detect.py`):** `CONF_THRESHOLD = 0.45`, `MIN_PASSABLE_RATIO = 0.15`, `TOO_LARGE_RATIO = 0.70` (stops if obstacle spans > 70% of frame width or neither side exceeds the minimum passable gap).

## Deployment Lesson: Windows YOLOv8 vs. Legacy Jetson Nano YOLOv5

A key systems-debugging lesson during Samsung Innovation Campus happened when moving from the Windows laptop onto the shared NVIDIA Jetson Nano robot:

- **Symptom:** OpenCV HSV lane following (`final.py`) worked cleanly on the car, while the initial YOLOv8 script (`run_car.py`) failed on the Jetson Nano even though the prototype worked on Windows.
- **Root Cause:** `run_car.py` targeted Ultralytics **YOLOv8** (`from ultralytics import YOLO`), whereas the reused Jetson Nano Ubuntu image already carried legacy Python and **YOLOv5** packages incompatible with the Windows YOLOv8 stack.
- **Resolution:** Instead of repeatedly retuning confidence or HSV thresholds, we audited the Jetson OS, Python, and package stack, switched on-car inference to the Jetson-compatible **YOLOv5** pipeline (`run&detect.py` via `torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')`), and trained matching YOLOv5s weights offline (`train_yolo.py`).

## Additional Notes

- [Architecture Notes](./ARCHITECTURE.md)
- [Training Notes](./TRAINING.md)
- [Script Reference](./API.md)
