# JetRacer YOLO Training Guide

Complete workflow for training custom obstacle detection models.

## Overview

Train YOLOv5/v8 models to detect obstacles in the JetRacer's driving path using custom datasets.

**Training Options:**
- **Cloud**: Google Colab (free GPU)
- **Local**: Desktop with NVIDIA GPU
- **Jetson**: Training on device (CPU-only, slow but possible)

---

## Dataset Preparation

### 1. Collect Images

**Methods:**
- Record video from JetRacer camera
- Extract frames: `ffmpeg -i video.mp4 -vf fps=2 frames/img_%04d.jpg`
- Capture stills during test runs

**Best Practices:**
- 200+ images minimum (500+ recommended)
- Diverse lighting conditions (indoor/outdoor, day/night)
- Various obstacle types and distances
- Include edge cases (partial occlusion, shadows)

### 2. Annotate Images

**Recommended Tool: Roboflow**

1. Create free account: https://roboflow.com
2. Create new project → Object Detection
3. Upload images
4. Annotate obstacles with bounding boxes
5. Label class: `obstacle`

**Alternative: LabelImg**
```bash
pip install labelImg
labelImg
```

### 3. Export Dataset

**Roboflow Export:**
- Format: YOLOv5 PyTorch
- Split: 70% train / 20% valid / 10% test
- Augmentation (optional):
  - Flip: Horizontal
  - Rotation: ±15°
  - Brightness: ±15%
  - Blur: Up to 1px

Download and extract to:
```
jetson_obstacle_avoidance/
└── dataset/
    └── Obstacle-Detection.v1/
        ├── data.yaml
        ├── train/
        │   ├── images/
        │   └── labels/
        ├── valid/
        │   ├── images/
        │   └── labels/
        └── test/
            ├── images/
            └── labels/
```

### 4. Verify `data.yaml`

```yaml
# data.yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1  # number of classes
names: ['obstacle']
```

---

## Training on Google Colab (Recommended)

### Setup Notebook

```python
# 1. Check GPU
!nvidia-smi

# 2. Clone YOLOv5
!git clone https://github.com/ultralytics/yolov5
%cd yolov5
!pip install -r requirements.txt

# 3. Upload dataset to Colab or mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Copy dataset from Drive
!cp -r /content/drive/MyDrive/datasets/Obstacle-Detection.v1 /content/dataset
```

### Train Model

```python
# YOLOv5s (smallest, fastest)
!python train.py \
  --img 416 \
  --batch 16 \
  --epochs 100 \
  --data /content/dataset/data.yaml \
  --weights yolov5s.pt \
  --cache \
  --project runs/train \
  --name obstacle-detector

# Monitor training
from IPython.display import Image
Image(filename='runs/train/obstacle-detector/results.png', width=800)
```

**Hyperparameters:**
- `--img`: Input size (416 for speed, 640 for accuracy)
- `--batch`: Batch size (16 for Colab, adjust based on GPU memory)
- `--epochs`: Training iterations (50-150 typical)
- `--weights`: Pretrained weights (yolov5s/m/l/x)
- `--cache`: Cache images in RAM (faster training)

### Download Trained Model

```python
# Download best weights
from google.colab import files
files.download('runs/train/obstacle-detector/weights/best.pt')
```

---

## Training on Local Desktop

### Prerequisites

```bash
# Install CUDA Toolkit (if not already installed)
# https://developer.nvidia.com/cuda-downloads

# Verify GPU
nvidia-smi

# Clone YOLOv5
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

### Train Command

```bash
python train.py \
  --img 640 \
  --batch 32 \
  --epochs 100 \
  --data ../dataset/Obstacle-Detection.v1/data.yaml \
  --weights yolov5s.pt \
  --cache \
  --device 0 \
  --workers 8 \
  --project runs/train \
  --name obstacle-detector
```

**GPU Memory Requirements:**
- YOLOv5s @ 640px, batch 32: ~6GB VRAM
- YOLOv5m @ 640px, batch 16: ~8GB VRAM
- YOLOv5l @ 640px, batch 8: ~10GB VRAM

**Monitor Training:**
```bash
# TensorBoard
tensorboard --logdir runs/train

# Or view results.png
open runs/train/obstacle-detector/results.png
```

---

## Training on Jetson Nano (CPU)

**Warning**: Very slow (~10-20x slower than GPU). Only for learning purposes.

### Using `train_yolo.py`

```python
# jetson_obstacle_avoidance/jetson_obstacle_avoidance/train_yolo.py
import subprocess
import sys

def train_yolov5():
    yolov5_dir = "/path/to/yolov5"
    data_yaml = "/path/to/dataset/data.yaml"
    
    venv_python = sys.executable
    
    command = [
        venv_python,
        "train.py",
        "--img", "416",          # Small size for CPU
        "--batch", "4",          # Very small batch
        "--epochs", "50",
        "--data", data_yaml,
        "--weights", "yolov5s.pt",
        "--device", "cpu",
        "--workers", "2",
        "--project", "runs/train",
        "--name", "obstacle-detector-cpu"
    ]
    
    subprocess.run(command, cwd=yolov5_dir)

if __name__ == "__main__":
    train_yolov5()
```

**Run:**
```bash
python train_yolo.py
```

**Expected Time**: 10-30 minutes per epoch (500+ minutes total)

---

## Model Evaluation

### Metrics

After training, check `runs/train/obstacle-detector/results.png`:

- **mAP@0.5**: Mean Average Precision (target: >0.80)
- **mAP@0.5:0.95**: Stricter metric (target: >0.60)
- **Precision**: True positives / (true + false positives) (target: >0.85)
- **Recall**: True positives / (true + false negatives) (target: >0.80)

### Validation

```bash
python val.py \
  --data dataset/data.yaml \
  --weights runs/train/obstacle-detector/weights/best.pt \
  --img 640 \
  --task test
```

### Inference Test

```python
from ultralytics import YOLO
import cv2

model = YOLO('runs/train/obstacle-detector/weights/best.pt')

# Test on single image
results = model('path/to/test_image.jpg')
results[0].show()

# Test on video
cap = cv2.VideoCapture('test_video.mp4')
while True:
    ret, frame = cap.read()
    if not ret: break
    
    results = model(frame)
    annotated = results[0].plot()
    cv2.imshow('Detection', annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
```

---

## Model Optimization

### 1. Export to TensorRT (Jetson)

**Massive speedup**: 2-3× faster inference on Jetson Nano

```python
from ultralytics import YOLO

model = YOLO('best.pt')
model.export(format='engine', device=0)  # Creates best.engine
```

**Use TensorRT model:**
```python
model = YOLO('best.engine')
results = model(frame)  # ~2-3× faster
```

### 2. Quantization to FP16

```python
model.export(format='engine', half=True)  # FP16 precision
```

Benefits:
- 50% smaller model size
- Faster inference
- Minimal accuracy loss (<1%)

### 3. Model Pruning (Advanced)

Reduce model size while maintaining accuracy:

```python
# Install pruning tools
pip install torch-pruning

# Apply pruning (see YOLOv5 docs for details)
```

---

## Hyperparameter Tuning

### Genetic Algorithm Tuning

YOLOv5 includes auto-hyperparameter tuning:

```bash
python train.py \
  --img 640 \
  --batch 16 \
  --epochs 100 \
  --data dataset/data.yaml \
  --weights yolov5s.pt \
  --hyp data/hyps/hyp.scratch-low.yaml \
  --evolve 300  # Run 300 generations
```

### Manual Tuning

Edit `data/hyps/hyp.scratch-low.yaml`:

```yaml
lr0: 0.01          # Initial learning rate
lrf: 0.1           # Final learning rate (lr0 * lrf)
momentum: 0.937    # SGD momentum
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
box: 0.05          # Box loss gain
cls: 0.5           # Classification loss gain
obj: 1.0           # Object loss gain
```

**Common Issues & Fixes:**
- **Overfitting**: Increase augmentation, reduce epochs
- **Underfitting**: Increase model size (yolov5s → yolov5m), train longer
- **Class imbalance**: Adjust `cls` weight, use weighted sampling

---

## Dataset Best Practices

### Data Augmentation

Enable in Roboflow or manually:

```yaml
# In data.yaml or augmentation config
hsv_h: 0.015       # HSV-Hue augmentation
hsv_s: 0.7         # HSV-Saturation
hsv_v: 0.4         # HSV-Value
degrees: 15.0      # Rotation
translate: 0.1     # Translation
scale: 0.5         # Scale
shear: 0.0         # Shear
perspective: 0.0   # Perspective
flipud: 0.0        # Flip up-down
fliplr: 0.5        # Flip left-right
mosaic: 1.0        # Mosaic augmentation
mixup: 0.0         # Mixup augmentation
```

### Class Balance

Ensure adequate samples per class:
- Minimum: 50 images per class
- Recommended: 200+ images per class
- Use class weights if imbalanced

---

## Troubleshooting

### Low mAP (<0.60)

**Causes:**
- Insufficient training data
- Poor annotations (misaligned boxes)
- Model too small for complexity
- Wrong hyperparameters

**Solutions:**
1. Add more diverse training images
2. Re-annotate with higher precision
3. Use larger model (yolov5m instead of yolov5s)
4. Train longer (150+ epochs)

### Model Detects Background as Obstacles

**Cause**: False positives from training data noise

**Solutions:**
- Add hard negative examples (empty track images)
- Lower confidence threshold in code
- Increase `cls` loss weight during training

### Slow Inference on Jetson

**Solutions:**
1. Export to TensorRT: `model.export(format='engine')`
2. Reduce input size: `--img 320` instead of 640
3. Use YOLOv5n (nano) instead of YOLOv5s
4. Disable unnecessary OpenCV visualizations

---

## Production Checklist

Before deploying trained model:

- [ ] mAP@0.5 > 0.75
- [ ] Test on held-out test set (not validation set)
- [ ] Real-world testing on physical track
- [ ] Edge case validation (shadows, reflections, partial obstacles)
- [ ] Inference speed meets requirements (<100ms per frame)
- [ ] Model exported to optimal format (TensorRT for Jetson)
- [ ] False positive rate acceptable (<5%)
- [ ] Fail-safe behavior tested (what happens on detection failure?)

---

**See Also:**
- [Architecture Guide](./ARCHITECTURE.md) - System design
- [API Reference](./API.md) - Function usage
- [README](./README.md) - Quick start
