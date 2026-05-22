#!/usr/bin/env python3
import cv2
import numpy as np
from jetracer.nvidia_racecar import NvidiaRacecar

# ----------- Camera CSI pipeline -----------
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

# Khởi tạo xe
car = NvidiaRacecar()
car.steering_gain = -1.0
car.throttle_gain = 0.3
car.steering = 0.0
car.throttle = 0.0

cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)

# steering mượt hơn
smooth_steering = 0.0  

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    roi = frame[int(height*2/3):height, 0:width]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Ngưỡng màu đen
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 106])
    mask = cv2.inRange(hsv, lower_black, upper_black)

    # Tìm contour (line)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] != 0:
            cx = int(M["m10"]/M["m00"])
            cy = int(M["m01"]/M["m00"])

            cv2.circle(roi, (cx, cy), 5, (0, 0, 255), -1)

            error = cx - (width // 2)
            k = 1.8   # hệ số khuếch đại
            steering = - (error / (width // 2)) * k
            steering = max(min(steering, 1.0), -1.0)

            # làm mượt steering (giảm trả lái quá nhanh)
            smooth_steering = 0.7 * smooth_steering + 0.3 * steering

            car.steering = smooth_steering
            car.throttle = 0.2   # tốc độ cố định

            cv2.putText(roi, f"Steering: {smooth_steering:.2f}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("ROI", roi)
    cv2.imshow("Mask", cv2.resize(mask, (320, 160)))

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):   # thoát
        break
    elif key == 32:       # Space -> dừng khẩn cấp
        car.throttle = 0.0
        car.steering = 0.0
        print("🚨 Emergency Stop!")

cap.release()
car.steering = 0.0
car.throttle = 0.0
cv2.destroyAllWindows()