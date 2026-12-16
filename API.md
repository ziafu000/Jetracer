# JetRacer Script Reference

Reference for the Python scripts actually present in this repository, aligned with the hardware split documented in [README.md](./README.md).

## Scripts Deployed on NVIDIA Jetson Nano

### `final.py` — OpenCV HSV Lane Following (Jetson Nano)

Pure lane-following script for the Jetson Nano CSI camera (`nvarguscamerasrc` GStreamer pipeline) and `NvidiaRacecar`.

- **`gstreamer_pipeline(capture_width=1280, capture_height=720, display_width=640, display_height=360, framerate=30, flip_method=0)`**: Builds the OpenCV `CAP_GSTREAMER` input pipeline string.
- **Line Detection:** Crops the lower third of the frame (`roi = frame[int(height*2/3):height, 0:width]`), converts BGR → HSV, masks dark track lines (`H: 0–180`, `S: 0–255`, `V: 0–106`), and finds the largest contour centroid `(cx, cy)`.
- **Steering & Throttle Control:**
  - `car.steering_gain = -1.0`, `car.throttle_gain = 0.3`
  - Proportional gain `k = 1.8`, clamped to `[-1.0, 1.0]`
  - Exponential steering smoothing: `smooth_steering = 0.7 * smooth_steering + 0.3 * steering`
  - Fixed throttle `0.2`; `Space` sets throttle and steering to `0.0`, `q` exits.

### `run&detect.py` — Jetson Nano Runtime: HSV Lane Following + YOLOv5 Obstacle Avoidance

Primary combined navigation script deployed on the Jetson Nano's pre-existing Ubuntu/YOLOv5 environment.

- **Model Loading:** `torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')` (expects custom weights `best.pt` trained via YOLOv5).
- **Thresholds:**
  - `CONF_THRESHOLD = 0.45`
  - `MIN_PASSABLE_RATIO = 0.15`
  - `TOO_LARGE_RATIO = 0.7`
- **`decide_action(x1, x2, frame_width)`**:
  - Computes obstacle width ratio `obs_ratio = (x2 - x1) / frame_width` and left/right passable ratios.
  - Returns `"stop"` if `obs_ratio > TOO_LARGE_RATIO`, else `"left"` or `"right"` toward the larger gap exceeding `MIN_PASSABLE_RATIO`, otherwise `"stop"`.
- **Fallback Behavior:** Defaults to `"line"` (OpenCV HSV lane following on the lower third ROI) whenever no obstacle passes `CONF_THRESHOLD`.

### `Detect_line.py` — Standalone Line Detection Test

Early standalone script using `jetcam.csi_camera.CSICamera` (`224×224`) to visualize binary black-line thresholding (`GaussianBlur` + `cv2.threshold` + contour filtering with area > 200 px) without motor actuation.

## Offline Windows Scripts (Not Deployed on Jetson Nano)

### `run_car.py` — Windows-Drafted YOLOv8 Prototype (Not Deployed on Jetson)

Prototype script drafted during laptop development against `from ultralytics import YOLO` (YOLOv8) with an abstract `MotorController` class and `argparse` CLI flags (`--model`, `--use-csi`, `--no-display`). Kept in the repository for reference; on-car Jetson deployment used `run&detect.py` (YOLOv5) instead due to the Jetson Nano's legacy Ubuntu/Python package stack.

### `jetson_obstacle_avoidance/jetson_obstacle_avoidance/train_yolo.py` — Offline YOLOv5s CPU Training Helper

Windows launcher script invoking `train.py` inside a separate local `ultralytics/yolov5` checkout (not committed to this repository) using `yolov5s.pt`, `--img 416`, `--batch 5`, `--epochs 50`, `--workers 4`, `--device cpu`.
