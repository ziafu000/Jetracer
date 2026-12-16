# JetRacer YOLOv5 Training Notes

Notes on the offline YOLOv5s training setup used in `jetson_obstacle_avoidance/jetson_obstacle_avoidance/train_yolo.py`.

## Datasets in Repository

The Roboflow exports committed under `jetson_obstacle_avoidance/jetson_obstacle_avoidance/dataset/` (captured August 2025) use YOLOv5 PyTorch format:

- `Black_line.v2i.yolov5pytorch/`
- `My_First_Project.v1i.yolov5pytorch/`

## Offline Training Parameters (`train_yolo.py`)

Training was run offline on a Windows laptop (CPU, 16 GB RAM) against a separate local `ultralytics/yolov5` clone (not vendored in this repository; update the local paths in `train_yolo.py` before running):

- **Base weights:** `yolov5s.pt`
- **Image size:** `416`
- **Batch size:** `5`
- **Epochs:** `50`
- **Workers:** `4`
- **Device:** `cpu`

After offline training completes, copy the resulting `best.pt` checkpoint into the Jetson Nano working directory alongside `run&detect.py`.
