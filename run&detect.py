#!/usr/bin/env python3
import cv2
import numpy as np
import torch
from jetracer.nvidia_racecar import NvidiaRacecar

# -------------------------------
# Load YOLOv5 model
# -------------------------------
# (cài ultralytics/yolov5 trước: git clone + pip install -r requirements.txt)
model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')  
CONF_THRESHOLD = 0.45
MIN_PASSABLE_RATIO = 0.15
TOO_LARGE_RATIO = 0.7

# -------------------------------
# Camera pipeline
# -------------------------------
def gstreamer_pipeline(
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=360,
    framerate=30,
    flip_method=0,
):
    return (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM), "
        "width=(int)%d, height=(int)%d, "
        "format=(string)NV12, framerate=(fraction)%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink"
        % (
            capture_width,
            capture_height,
            framerate,
            flip_method,
            display_width,
            display_height,
        )
    )

# -------------------------------
# Xe
# -------------------------------
car = NvidiaRacecar()
car.steering_gain = -1.0
car.throttle_gain = 0.3
car.steering = 0.0
car.throttle = 0.0

cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)

smooth_steering = 0.0  

# -------------------------------
# Hàm quyết định tránh vật cản
# -------------------------------
def decide_action(x1, x2, frame_width):
    obs_w = x2 - x1
    obs_ratio = obs_w / frame_width
    left_gap = x1 / frame_width
    right_gap = (frame_width - x2) / frame_width

    if obs_ratio > TOO_LARGE_RATIO:
        return "stop"
    elif left_gap > right_gap and left_gap > MIN_PASSABLE_RATIO:
        return "left"
    elif right_gap >= left_gap and right_gap > MIN_PASSABLE_RATIO:
        return "right"
    else:
        return "stop"

# -------------------------------
# Main loop
# -------------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    roi = frame[int(h*2/3):h, 0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 106])
    mask = cv2.inRange(hsv, lower_black, upper_black)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    action = "line"  # default follow line

    # ----------------- YOLO detect obstacle -----------------
    results = model(frame)
    detections = results.xyxy[0].cpu().numpy()

    if len(detections) > 0:
        # chọn bbox lớn nhất
        detections = [d for d in detections if d[4] >= CONF_THRESHOLD]
        if detections:
            detections.sort(key=lambda d: d[2]-d[0], reverse=True)
            x1, y1, x2, y2, conf, cls = detections[0]
            x1, x2 = int(x1), int(x2)
            action = decide_action(x1, x2, w)
            cv2.rectangle(frame, (x1, int(y1)), (x2, int(y2)), (0,0,255), 2)
            cv2.putText(frame, f"Obstacle {action}", (x1, int(y1)-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    # ----------------- Nếu không bị override bởi obstacle -> follow line -----------------
    if action == "line" and contours:
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] != 0:
            cx = int(M["m10"]/M["m00"])
            cv2.circle(roi, (cx, int(h/6)), 5, (0, 0, 255), -1)

            error = cx - (w // 2)
            k = 1.8
            steering = - (error / (w // 2)) * k
            steering = max(min(steering, 1.0), -1.0)
            smooth_steering = 0.7 * smooth_steering + 0.3 * steering

            car.steering = smooth_steering
            car.throttle = 0.2
            cv2.putText(roi, f"Line steer:{smooth_steering:.2f}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # ----------------- Thực thi hành động obstacle -----------------
    elif action == "left":
        car.steering = -0.6
        car.throttle = 0.15
    elif action == "right":
        car.steering = 0.6
        car.throttle = 0.15
    elif action == "stop":
        car.steering = 0.0
        car.throttle = 0.0
        print("🚨 STOP: obstacle too large")

    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", cv2.resize(mask, (320,160)))

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == 32:
        car.steering = 0.0
        car.throttle = 0.0
        print("🚨 Emergency Stop!")

cap.release()
car.steering = 0.0
car.throttle = 0.0
cv2.destroyAllWindows()
