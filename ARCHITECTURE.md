# JetRacer Architecture

Detailed system design and component interaction for the autonomous vehicle system.

## System Overview

JetRacer implements a **reactive autonomous navigation system** combining:
- Computer vision preprocessing (OpenCV)
- Deep learning inference (YOLO)
- Real-time decision making
- Hardware motor control

### Design Philosophy

**Reactive vs Predictive**: The system reacts to immediate sensor input rather than building world models. This reduces latency and computational overhead on embedded hardware.

**Fail-Safe First**: Every decision path includes fallback logic. Unknown states default to safe stop.

**Hardware-Optimized**: Pipeline designed for Jetson Nano's specific capabilities (CUDA, TensorRT, GStreamer).

## Component Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     SENSOR LAYER                             │
│  ┌──────────────────────────────────────────────┐            │
│  │  CSI Camera (IMX219)                         │            │
│  │  - 8MP sensor, 1280×720 @ 30fps             │            │
│  │  - Hardware ISP via nvarguscamerasrc         │            │
│  └─────────────────┬────────────────────────────┘            │
└────────────────────┼─────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                   PERCEPTION LAYER                           │
│  ┌─────────────────────┐    ┌─────────────────────┐         │
│  │  Line Detection     │    │ Obstacle Detection  │         │
│  │  ┌──────────────┐   │    │  ┌──────────────┐  │         │
│  │  │ HSV Convert  │   │    │  │ YOLO Inference│ │         │
│  │  │ Threshold    │   │    │  │ (TensorRT)   │  │         │
│  │  │ Morphology   │   │    │  │ NMS Filter   │  │         │
│  │  │ Contour Det. │   │    │  │ Bbox Extract │  │         │
│  │  └──────┬───────┘   │    │  └──────┬───────┘  │         │
│  │         │            │    │         │           │         │
│  │  ┌──────▼───────┐   │    │  ┌──────▼───────┐  │         │
│  │  │ Center Point │   │    │  │ Bbox Coords  │  │         │
│  │  └──────────────┘   │    │  └──────────────┘  │         │
│  └─────────┬───────────┘    └─────────┬───────────┘         │
└────────────┼──────────────────────────┼─────────────────────┘
             │                          │
             └────────────┬─────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                   DECISION LAYER                             │
│  ┌────────────────────────────────────────────┐              │
│  │  State Evaluator                           │              │
│  │  ┌──────────────────────────────────┐      │              │
│  │  │ Priority Check:                  │      │              │
│  │  │ 1. Obstacle present?             │      │              │
│  │  │ 2. Compute track edges at y      │      │              │
│  │  │ 3. Calculate left/right gaps     │      │              │
│  │  │ 4. Apply decision rules          │      │              │
│  │  └──────────────┬───────────────────┘      │              │
│  │                 │                           │              │
│  │  ┌──────────────▼────────────────────┐     │              │
│  │  │ Action Selection:                 │     │              │
│  │  │ - stop (gap < threshold)          │     │              │
│  │  │ - evade_left (left_gap > right)   │     │              │
│  │  │ - evade_right (right_gap > left)  │     │              │
│  │  │ - go (no obstacle, follow line)   │     │              │
│  │  └───────────────────────────────────┘     │              │
│  └────────────────────┬───────────────────────┘              │
└───────────────────────┼──────────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                   CONTROL LAYER                              │
│  ┌────────────────────────────────────────────┐              │
│  │  Motor Controller (NvidiaRacecar)          │              │
│  │  ┌──────────────────────────────────┐      │              │
│  │  │ Steering Command Generator:      │      │              │
│  │  │ - Proportional error correction  │      │              │
│  │  │ - Exponential moving average     │      │              │
│  │  │ - Gain adjustment                │      │              │
│  │  └──────────────┬───────────────────┘      │              │
│  │                 │                           │              │
│  │  ┌──────────────▼───────────────────┐      │              │
│  │  │ Throttle Command Generator:      │      │              │
│  │  │ - Context-aware speed selection  │      │              │
│  │  │ - Emergency stop override        │      │              │
│  │  └──────────────────────────────────┘      │              │
│  └────────────────────┬───────────────────────┘              │
└───────────────────────┼──────────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                   ACTUATOR LAYER                             │
│  ┌──────────────────┐      ┌──────────────────┐             │
│  │ Steering Servo   │      │  Drive Motors    │             │
│  │ (PWM Control)    │      │  (H-Bridge)      │             │
│  └──────────────────┘      └──────────────────┘             │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow

### Frame Processing Pipeline

```python
# 1. CAMERA ACQUISITION (Hardware-accelerated)
CSI Camera → nvarguscamerasrc → NVMM Buffer → BGRx Conversion

# 2. PERCEPTION (Parallel processing)
Thread 1: Line Detection
  BGR → HSV → Threshold → Contours → Center Point (cx, cy)

Thread 2: Obstacle Detection  
  BGR → YOLO Input → Inference → NMS → Bounding Boxes [(x1,y1,x2,y2)]

# 3. DECISION
if obstacle_detected:
    track_left, track_right = get_edges_at_y(line_mask, obstacle_cy)
    gap_left = x1 - track_left
    gap_right = track_right - x2
    action = select_action(gap_left, gap_right, obstacle_width)
else:
    error = line_cx - frame_center_x
    action = "follow_line"

# 4. CONTROL
if action == "follow_line":
    steering = -K * (error / half_width)
    throttle = 0.2
elif action == "evade_left":
    steering = -0.6
    throttle = 0.15
# ... etc

# 5. ACTUATION
car.steering = smooth_steering  # Exponential moving average
car.throttle = throttle
```

## Key Algorithms

### 1. Line Detection Algorithm

**Purpose**: Extract track centerline from camera image

**Steps**:
1. **ROI Extraction**: Crop to lower 2/3 of frame (reduces sky/horizon noise)
2. **Color Space Conversion**: BGR → HSV (robust to lighting changes)
3. **Thresholding**: Isolate black pixels (H: 0-180, S: 0-255, V: 0-106)
4. **Noise Reduction**: Gaussian blur (5×5 kernel) + morphological closing
5. **Contour Detection**: `cv2.findContours()` with `RETR_EXTERNAL`
6. **Moment Calculation**: Compute centroid (cx, cy) of largest contour

**Complexity**: O(n) where n = pixel count in ROI  
**Latency**: ~5ms on Jetson Nano

### 2. Obstacle Detection Algorithm

**Purpose**: Identify and localize obstacles in driving path

**Model**: YOLOv5s/YOLOv8n (lightweight variants)
- Input: 416×416 RGB image
- Output: [x1, y1, x2, y2, confidence, class]
- Post-processing: NMS with IoU threshold 0.45

**Optimization**:
- TensorRT conversion for 2-3× speedup
- FP16 precision on Jetson
- Single-class detection (faster than multi-class)

**Complexity**: O(1) per inference (fixed architecture)  
**Latency**: ~50-80ms on Jetson Nano (TensorRT), ~150ms (PyTorch)

### 3. Gap Analysis Algorithm

**Purpose**: Determine if obstacle can be safely bypassed

**Input**:
- Obstacle bounding box: (x1, y1, x2, y2)
- Line mask: Binary image of track
- Frame dimensions: (width, height)

**Process**:
```python
def decide_action_from_bbox(x1, x2, left_edge, right_edge, track_width):
    obstacle_w = x2 - x1
    gap_left = x1 - left_edge
    gap_right = right_edge - x2
    
    # Normalize to percentages
    obs_ratio = obstacle_w / track_width
    gap_left_ratio = gap_left / track_width
    gap_right_ratio = gap_right / track_width
    
    # Decision tree
    if obs_ratio > TOO_LARGE_RATIO:
        return "stop"  # Obstacle blocks entire track
    
    if gap_left_ratio > gap_right_ratio and gap_left_ratio > MIN_PASSABLE:
        return "evade_left"  # Left side has more room
    
    if gap_right_ratio >= gap_left_ratio and gap_right_ratio > MIN_PASSABLE:
        return "evade_right"  # Right side has more room
    
    return "stop"  # Both gaps too narrow
```

**Thresholds**:
- `MIN_PASSABLE_RATIO = 0.12` → Minimum 12% track width to attempt pass
- `TOO_LARGE_RATIO = 0.7` → Stop if obstacle > 70% track width

### 4. Steering Control Algorithm

**Purpose**: Smooth, proportional steering response

**Type**: Proportional controller with exponential smoothing

```python
# Error calculation (proportional term)
error = line_cx - (frame_width // 2)
steering_raw = -K * (error / (frame_width / 2))

# Exponential moving average (smoothing)
smooth_steering = α * smooth_steering_prev + (1 - α) * steering_raw

# Clamping
steering_final = clamp(smooth_steering, -1.0, 1.0)
```

**Parameters**:
- K = 1.8 (proportional gain)
- α = 0.7 (smoothing factor, higher = more damping)

**Rationale**: 
- Pure P-controller (no I/D terms) for simplicity
- Smoothing prevents oscillation at high speeds
- Negative gain accounts for servo polarity

## Performance Characteristics

### Computational Budget (Jetson Nano)

| Component | CPU Usage | GPU Usage | Latency | Memory |
|-----------|-----------|-----------|---------|--------|
| Camera Capture | 5% | 10% (ISP) | 33ms | 20MB |
| Line Detection | 15% | 0% | 5ms | 5MB |
| YOLO Inference | 0% | 80% | 50ms | 150MB |
| Decision Logic | 2% | 0% | <1ms | 1MB |
| Visualization | 10% | 15% | 10ms | 10MB |
| **Total** | **32%** | **95%** | **~100ms** | **186MB** |

### Timing Analysis

```
Frame N acquisition:        t=0ms
  ├─ Line detection:        t=5ms
  ├─ YOLO inference:        t=50ms (parallel)
  └─ Decision:              t=55ms
     └─ Motor command:      t=56ms

Frame N+1 acquisition:      t=33ms (overlapped)
```

**Effective FPS**: ~15-18 frames/second  
**Control Loop Rate**: ~15 Hz (adequate for <2 m/s speeds)

## State Machine

```
┌─────────┐
│  INIT   │ → Initialize camera, load model, zero motors
└────┬────┘
     │
     ▼
┌─────────┐
│  READY  │ ← Waiting for first valid frame
└────┬────┘
     │
     ▼
┌──────────────────┐
│  LINE_FOLLOWING  │ ← Default state, no obstacles
└────┬─────────────┘
     │
     │ Obstacle detected
     ▼
┌──────────────────┐
│  GAP_ANALYSIS    │ → Compute evasion strategy
└────┬─────────────┘
     │
     ├─ Gap sufficient → EVADING_LEFT / EVADING_RIGHT
     └─ Gap too small  → STOPPED
```

## Thread Model

**Single-threaded event loop** (simpler, avoids race conditions on motor control)

```python
while True:
    frame = camera.read()        # Blocking ~33ms
    
    line_mask = detect_line(frame)      # ~5ms
    obstacles = yolo.detect(frame)      # ~50ms
    
    action = decide(line_mask, obstacles)  # <1ms
    motor.execute(action)                  # <1ms
    
    cv2.imshow(frame)           # ~10ms
```

**No threading needed** because:
- Camera read is naturally paced (30 FPS)
- YOLO runs on GPU (CPU remains available)
- Total loop time (~100ms) < camera frame interval (33ms × 3)

## Failure Modes & Recovery

| Failure | Detection | Recovery |
|---------|-----------|----------|
| **Line lost** | No contours detected | Stop, wait 1s, retry |
| **Camera disconnect** | `cap.read()` returns False | Log error, exit gracefully |
| **YOLO crash** | Exception during inference | Skip obstacle detection, continue line following |
| **Obstacle too close** | Bbox covers >70% frame | Emergency stop, wait for manual intervention |
| **Steering saturation** | Command hits -1.0 or +1.0 | Reduce speed, increase turn radius |

## Extensibility Points

### Adding New Sensors
Implement sensor interface:
```python
class SensorInterface:
    def read(self) -> np.ndarray:
        pass
```

### Custom Decision Logic
Override decision function:
```python
def decide_action(perception_data: dict) -> Action:
    # Your logic here
    pass
```

### Alternative Controllers
Implement controller interface:
```python
class ControllerInterface:
    def forward(self, duration=None): pass
    def left(self, duration=None): pass
    def right(self, duration=None): pass
    def stop(self): pass
```

---

**See Also**:
- [API Reference](./API.md) - Function signatures
- [README](./README.md) - Quick start guide
- [Training Guide](./TRAINING.md) - Model training workflow
