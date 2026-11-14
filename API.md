# JetRacer API Reference

Complete function signatures, parameters, and usage examples for all core components.

## Core Modules

### `Detect_line.py`

Simple line detection demonstration module.

#### `detect_black_lines(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]`

Detects black lines in the input frame using HSV thresholding.

**Parameters:**
- `frame` (np.ndarray): BGR image from camera, shape (224, 224, 3)

**Returns:**
- `result_frame` (np.ndarray): Annotated frame with contours drawn
- `binary_view` (np.ndarray): Binary threshold image showing detected lines

**Example:**
```python
from jetcam.csi_camera import CSICamera
import cv2

camera = CSICamera(width=224, height=224, capture_fps=30)
frame = camera.read()
result, binary = detect_black_lines(frame)
cv2.imshow("Result", result)
```

**Algorithm:**
1. Crop to lower half (reduces horizon noise)
2. Convert BGR → HSV
3. Gaussian blur (5×5)
4. Threshold: V < 60 → black regions
5. Find contours with area > 200px

---

### `final.py`

Production line-following implementation with smooth steering control.

#### `gstreamer_pipeline(...) -> str`

Generates GStreamer pipeline string for CSI camera on Jetson.

**Parameters:**
- `capture_width` (int): Camera capture width (default: 1280)
- `capture_height` (int): Camera capture height (default: 720)
- `display_width` (int): Output frame width (default: 640)
- `display_height` (int): Output frame height (default: 360)
- `framerate` (int): FPS (default: 30)
- `flip_method` (int): Rotation 0-3 (default: 0)

**Returns:**
- `str`: GStreamer pipeline string for `cv2.VideoCapture()`

**Example:**
```python
pipeline = gstreamer_pipeline(
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=360,
    framerate=30,
    flip_method=2  # Rotate 180°
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
```

#### Line Following Control Loop

**Global Variables:**
- `car` (NvidiaRacecar): Motor controller instance
- `car.steering` (float): Steering value [-1.0, 1.0]
- `car.throttle` (float): Speed value [0.0, 1.0]
- `smooth_steering` (float): Exponentially smoothed steering command

**Control Algorithm:**
```python
# Error calculation
error = cx - (width // 2)  # Pixels from center
k = 1.8                     # Proportional gain
steering = -(error / (width // 2)) * k

# Exponential smoothing
smooth_steering = 0.7 * smooth_steering + 0.3 * steering

# Apply to motors
car.steering = smooth_steering
car.throttle = 0.2
```

**Tuning Parameters:**
- `k`: Higher = sharper turns (range: 1.0-3.0)
- `smooth_factor`: Higher = more damping (range: 0.5-0.9)
- `throttle`: Base speed (range: 0.1-0.3 for beginners)

---

### `run_car.py`

Full obstacle avoidance system with YOLOv8.

#### `detect_line_mask(frame, threshold=50, min_area=500) -> np.ndarray`

Extracts binary mask of track lines.

**Parameters:**
- `frame` (np.ndarray): BGR input image
- `threshold` (int): Grayscale threshold for black detection (default: 50)
- `min_area` (int): Minimum contour area in pixels (default: 500)

**Returns:**
- `mask` (np.ndarray): Binary mask (dtype=uint8, 255=line, 0=background)

**Example:**
```python
frame = cap.read()
line_mask = detect_line_mask(frame, threshold=50, min_area=500)

# Use mask to find track center
ys, xs = np.where(line_mask > 0)
if xs.size > 0:
    center_x = int(xs.mean())
```

#### `compute_track_edges_at_y(line_mask, y) -> tuple[int, int]`

Finds leftmost and rightmost track pixels at given row.

**Parameters:**
- `line_mask` (np.ndarray): Binary mask from `detect_line_mask()`
- `y` (int): Row index to sample

**Returns:**
- `left_x` (int): Leftmost line pixel x-coordinate
- `right_x` (int): Rightmost line pixel x-coordinate

**Example:**
```python
obstacle_y = 240  # Obstacle center y-coordinate
left_edge, right_edge = compute_track_edges_at_y(line_mask, obstacle_y)
track_width = right_edge - left_edge
```

#### `decide_action_from_bbox(...) -> tuple[str, dict]`

Gap analysis decision logic for obstacle avoidance.

**Parameters:**
- `x1` (int): Obstacle bounding box left
- `x2` (int): Obstacle bounding box right
- `left_edge` (int): Track left boundary
- `right_edge` (int): Track right boundary
- `track_width` (int): Total track width in pixels
- `too_large_ratio` (float): Stop threshold (default: 0.7)
- `min_passable_ratio` (float): Minimum gap ratio (default: 0.12)

**Returns:**
- `action` (str): One of `"go"`, `"evade_left"`, `"evade_right"`, `"stop"`
- `details` (dict): Contains gap metrics:
  - `gap_left_px` (int): Left gap in pixels
  - `gap_right_px` (int): Right gap in pixels
  - `gap_left_ratio` (float): Left gap / track_width
  - `gap_right_ratio` (float): Right gap / track_width
  - `obstacle_w_ratio` (float): Obstacle width / track_width

**Example:**
```python
# Obstacle detected at (x1=200, y1=150, x2=400, y2=300)
left_edge, right_edge = compute_track_edges_at_y(line_mask, y=225)
track_width = right_edge - left_edge

action, details = decide_action_from_bbox(
    x1=200, x2=400,
    left_edge=left_edge,
    right_edge=right_edge,
    track_width=track_width
)

print(f"Action: {action}")
print(f"Left gap: {details['gap_left_ratio']:.2%}")
print(f"Right gap: {details['gap_right_ratio']:.2%}")

# Execute action
if action == "evade_left":
    car.steering = -0.6
    car.throttle = 0.15
```

#### `MotorController` Class

Abstract motor interface (replace with actual hardware commands).

**Methods:**

```python
class MotorController:
    def forward(self, duration: Optional[float] = None) -> None:
        """Drive forward. If duration specified, block for that time."""
        
    def left(self, duration: Optional[float] = None) -> None:
        """Turn left. If duration specified, block for that time."""
        
    def right(self, duration: Optional[float] = None) -> None:
        """Turn right. If duration specified, block for that time."""
        
    def stop(self) -> None:
        """Stop all motors immediately."""
```

**Implementation Example:**
```python
from jetracer.nvidia_racecar import NvidiaRacecar

class JetracerMotorController(MotorController):
    def __init__(self):
        self.car = NvidiaRacecar()
        self.car.steering_gain = -1.0
        self.car.throttle_gain = 0.3
    
    def forward(self, duration=None):
        self.car.steering = 0.0
        self.car.throttle = 0.2
        if duration:
            time.sleep(duration)
    
    def left(self, duration=None):
        self.car.steering = -0.6
        self.car.throttle = 0.15
        if duration:
            time.sleep(duration)
    
    def right(self, duration=None):
        self.car.steering = 0.6
        self.car.throttle = 0.15
        if duration:
            time.sleep(duration)
    
    def stop(self):
        self.car.steering = 0.0
        self.car.throttle = 0.0
```

---

### `run&detect.py`

Legacy YOLOv5 integration (superseded by `run_car.py`).

#### Key Differences from `run_car.py`:

| Feature | run&detect.py | run_car.py |
|---------|---------------|------------|
| YOLO Version | v5 (torch.hub) | v8 (ultralytics) |
| Detection API | `results.xyxy[0]` | `results[0].boxes` |
| Gap Analysis | Simplified | Full algorithm |
| Motor Control | Direct assignment | MotorController class |

---

## YOLO Model Interface

### YOLOv8 (Ultralytics)

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")
results = model(frame)  # Inference

# Access detections
for box in results[0].boxes:
    x1, y1, x2, y2 = box.xyxy[0]  # Coordinates
    conf = box.conf[0]             # Confidence
    cls = box.cls[0]               # Class ID
```

### YOLOv5 (PyTorch Hub)

```python
import torch

model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')
results = model(frame)

# Access detections
detections = results.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2, conf, cls]
```

---

## Configuration Constants

### Global Parameters

```python
# Camera
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360
FRAMERATE = 30

# YOLO
MODEL_PATH = "runs/detect/obstacle-detector/weights/best.pt"
CONF_THRESHOLD = 0.45

# Gap Analysis
TOO_LARGE_RATIO = 0.7    # Stop if obstacle > 70% track
MIN_PASSABLE_RATIO = 0.12  # Need 12% gap to pass

# Line Detection
LINE_THRESHOLD = 50      # Grayscale value for "black"
MIN_CONTOUR_AREA = 500   # Pixels

# Motor Control
STEERING_GAIN = -1.0
THROTTLE_GAIN = 0.3
STEERING_K = 1.8         # Proportional gain
SMOOTH_ALPHA = 0.7       # EMA coefficient

# HSV Thresholds (for black lines)
LOWER_BLACK = np.array([0, 0, 0])
UPPER_BLACK = np.array([180, 255, 106])
```

---

## Command-Line Interface

### `run_car.py` CLI

```bash
python run_car.py [OPTIONS]

Options:
  --model PATH          Path to trained .pt model
                        (default: runs/detect/obstacle-detector/weights/best.pt)
  
  --use-csi            Use Jetson CSI camera pipeline
                        (default: False, uses device index)
  
  --device INT         Camera device index if not using CSI
                        (default: 0)

Examples:
  # Use CSI camera with custom model
  python run_car.py --model models/my_model.pt --use-csi
  
  # Use USB camera (device 0)
  python run_car.py --device 0
```

---

## Error Handling

### Common Exceptions

```python
try:
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("Camera failed to open")
except Exception as e:
    print(f"[ERROR] Camera: {e}")
    # Fallback or exit

try:
    results = model(frame)
except Exception as e:
    print(f"[WARN] YOLO inference failed: {e}")
    # Skip obstacle detection, continue line following
```

### Graceful Shutdown

```python
# Always cleanup on exit
try:
    # Main loop
    while True:
        # ...
except KeyboardInterrupt:
    print("\n[INFO] Shutting down...")
finally:
    cap.release()
    car.steering = 0.0
    car.throttle = 0.0
    cv2.destroyAllWindows()
```

---

## Performance Profiling

```python
import time

# Measure component latency
t0 = time.time()
line_mask = detect_line_mask(frame)
t1 = time.time()
results = model(frame)
t2 = time.time()
action, details = decide_action_from_bbox(...)
t3 = time.time()

print(f"Line detection: {(t1-t0)*1000:.1f}ms")
print(f"YOLO inference: {(t2-t1)*1000:.1f}ms")
print(f"Decision logic: {(t3-t2)*1000:.1f}ms")
```

---

**See Also:**
- [Architecture Guide](./ARCHITECTURE.md) - System design
- [README](./README.md) - Quick start
- [Training Guide](./TRAINING.md) - Model training
