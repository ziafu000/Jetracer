# JetRacer Architecture

Factual overview of the perception, decision, and actuation pipeline implemented in `final.py` and `run&detect.py`.

## System Pipeline (Jetson Nano Runtime)

```text
CSI Camera (nvarguscamerasrc -> GStreamer -> OpenCV BGR frame)
        │
        ├──► HSV Lane Mask (lower 1/3 ROI, V <= 106 -> largest contour centroid)
        │
        └──► YOLOv5 Obstacle Detection (run&detect.py via torch.hub 'ultralytics/yolov5')
                    │
                    ▼
        Gap-Ratio Decision Logic (decide_action: line / left / right / stop)
                    │
                    ▼
        NvidiaRacecar Actuation (smoothed proportional steering + throttle)
```

## Components Implemented in Code

1. **Camera Input (`gstreamer_pipeline`):** Captures `1280×720 @ 30 fps` from `nvarguscamerasrc`, scales to `640×360` via `nvvidconv`, and converts to OpenCV BGR frames (`cv2.CAP_GSTREAMER`).
2. **HSV Lane Following (`final.py`, `run&detect.py`):** Restricts contour detection to the bottom third of the frame (`h*2/3 : h`) to reduce background clutter, tracks the largest black-line contour centroid, and computes smoothed proportional steering (`0.7 * prev + 0.3 * current`).
3. **YOLOv5 Obstacle Avoidance (`run&detect.py`):** Runs PyTorch inference through `torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')`, filters boxes with confidence ≥ `0.45`, selects the widest obstacle, and chooses `"left"`, `"right"`, or `"stop"` based on free track-edge ratios (`MIN_PASSABLE_RATIO = 0.15`, `TOO_LARGE_RATIO = 0.70`).
4. **Motor Control (`jetracer.nvidia_racecar.NvidiaRacecar`):** Applies `steering_gain = -1.0` and `throttle_gain = 0.3`, zeroing throttle on `"stop"` or emergency key press (`Space` / `q`).

## Scope & Measurement Notes

- **PyTorch Runtime Only:** The scripts in this repository run standard PyTorch/OpenCV inference directly; no TensorRT, ONNX export, or FP16 conversion code is implemented here.
- **No Logged Benchmarks:** Exact per-frame latency, FPS, and RAM/GPU telemetry were not logged during the August 2025 Samsung Innovation Campus sessions, so no synthetic performance numbers are claimed.
- **Windows vs. Jetson Split:** `run_car.py` (Ultralytics YOLOv8) was an offline laptop prototype; on-car execution used `final.py` and `run&detect.py` (YOLOv5) to match the shared Jetson Nano Ubuntu environment.
