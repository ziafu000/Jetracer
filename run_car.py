#!/usr/bin/env python3
"""
run_car_full.py

Complete obstacle-avoidance loop for a Jetson Racer:
- YOLOv8 detection (single class 'obstacle')
- line detection (simple threshold + contour -> line_mask)
- compute gaps between obstacle bounding box and the left/right edges of the line at obstacle vertical
- decide action: go / evade_left / evade_right / stop (if obstacle too large)
- hook points for real motor control (see MotorController)
"""

import time
import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from jetracer.nvidia_racecar import NvidiaRacecar


car = NvidiaRacecar()


# ----------------------------
# ---------- CONFIG ----------
# ----------------------------
MODEL_PATH = "runs/detect/obstacle-detector/weights/best.pt"  # <- adjust if needed
CONF_THRESHOLD = 0.45   # detection confidence threshold
TOO_LARGE_RATIO = 0.7   # if obstacle width > 70% of track width -> STOP
# minimal pixel gap to consider a side passable (percentage of track width)
MIN_PASSABLE_RATIO = 0.12

# Camera pipeline for Jetson (change to camera index if not on Jetson)
CSI_PIPELINE = (
    "nvarguscamerasrc ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
    "nvvidconv flip-method=2 ! video/x-raw, width=640, height=480, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! appsink"
)


# ----------------------------
# ---- Motor controller ------
# ----------------------------
class MotorController:
    """
    Abstract motor controller.
    Replace the methods with real commands for your Jetson Racer hardware.
    Example implementations:
     - JetRacer (NVIDIA) Python API
     - RPi.GPIO + motor driver
     - PWM via PCA9685 (Adafruit)
     - Serial or UART commands to microcontroller
    """

    def __init__(self):
        # TODO: initialize your motor library / serial / pwm here
        # e.g. self.car = NvidiaRacecar() or init GPIO pins
        self._last_action = None

    def forward(self, duration=None):
        self._do_action("FORWARD", duration)

    def left(self, duration=None):
        self._do_action("LEFT", duration)

    def right(self, duration=None):
        self._do_action("RIGHT", duration)

    def stop(self):
        self._do_action("STOP")

    def _do_action(self, action, duration=None):
        # Default behavior: just print. Replace with real commands.
        if action != self._last_action:
            print(f"[MOTOR] {action}")
            self._last_action = action
        if duration:
            time.sleep(duration)
            # Optionally stop after duration:
            # self.stop()


# ----------------------------
# ---- Line detection fn -----
# ----------------------------
def detect_line_mask(frame, threshold=50, min_area=500):
    """
    Return a binary mask of detected (black) line(s) and optionally line centroid x.
    - frame: BGR image
    - threshold: grayscale threshold (use THRESH_BINARY_INV because line is dark)
    - min_area: minimum contour area to consider
    Returns: (line_mask) where line_mask dtype=uint8 with 255 for line
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Simple adaptive could be used, but keep it deterministic:
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    # Optional: morphological clean
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(clean)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            cv2.drawContours(mask, [cnt], -1, 255, -1)

    return mask


def compute_track_edges_at_y(line_mask, y):
    """
    For a binary line_mask, compute the leftmost and rightmost x coordinate where mask > 0 at row y.
    If none on that row, fallback to global min/max of mask.
    Returns (left_x, right_x) in pixel coordinates.
    """
    h, w = line_mask.shape
    y = int(np.clip(y, 0, h - 1))
    row = line_mask[y, :]
    xs = np.where(row > 0)[0]
    if xs.size > 0:
        return int(xs.min()), int(xs.max())
    # fallback: global
    ys, xs_all = np.where(line_mask > 0)
    if xs_all.size > 0:
        return int(xs_all.min()), int(xs_all.max())
    # no line detected; fallback to full image width
    return 0, w - 1


# ----------------------------
# ---- Decision helper ------
# ----------------------------
def decide_action_from_bbox(x1, x2, left_edge, right_edge, track_width, too_large_ratio=TOO_LARGE_RATIO,
                            min_passable_ratio=MIN_PASSABLE_RATIO):
    """
    Given bounding box (x1,x2) and line edges, compute gap on left/right and decide action.
    Returns: action_str, details_dict
    details contains gap_left_px, gap_right_px, gap_left_ratio, gap_right_ratio, obstacle_width_ratio
    """
    obstacle_w = x2 - x1
    gap_left = max(0, x1 - left_edge)      # px between left_edge and left side of obstacle
    gap_right = max(0, right_edge - x2)    # px between right side of obstacle and right_edge

    gap_left_ratio = gap_left / track_width
    gap_right_ratio = gap_right / track_width
    obstacle_w_ratio = obstacle_w / track_width

    # If obstacle occupies too much of the track -> stop
    if obstacle_w_ratio >= too_large_ratio:
        return "stop", {"gap_left_px": gap_left, "gap_right_px": gap_right,
                        "gap_left_ratio": gap_left_ratio, "gap_right_ratio": gap_right_ratio,
                        "obstacle_w_ratio": obstacle_w_ratio}

    # Choose the side with larger gap, ensure gap is at least passable threshold
    if gap_left_ratio >= gap_right_ratio and gap_left_ratio >= min_passable_ratio:
        return "evade_left", {"gap_left_px": gap_left, "gap_right_px": gap_right,
                              "gap_left_ratio": gap_left_ratio, "gap_right_ratio": gap_right_ratio,
                              "obstacle_w_ratio": obstacle_w_ratio}
    elif gap_right_ratio > gap_left_ratio and gap_right_ratio >= min_passable_ratio:
        return "evade_right", {"gap_left_px": gap_left, "gap_right_px": gap_right,
                               "gap_left_ratio": gap_left_ratio, "gap_right_ratio": gap_right_ratio,
                               "obstacle_w_ratio": obstacle_w_ratio}
    else:
        # Both sides too narrow -> stop
        return "stop", {"gap_left_px": gap_left, "gap_right_px": gap_right,
                        "gap_left_ratio": gap_left_ratio, "gap_right_ratio": gap_right_ratio,
                        "obstacle_w_ratio": obstacle_w_ratio}


# ----------------------------
# -------- Main loop -------
# ----------------------------
def main(args):
    # Load model
    print("[INFO] Loading YOLO model:", args.model)
    model = YOLO(args.model)

    # Camera
    if args.use_csi:
        print("[INFO] Using CSI pipeline")
        cap = cv2.VideoCapture(CSI_PIPELINE, cv2.CAP_GSTREAMER)
    else:
        print("[INFO] Using device index", args.device)
        cap = cv2.VideoCapture(args.device)

    motor = MotorController()

    # Simple debounce for stop alert (so you don't print repeatedly)
    stop_alert_sent = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Camera read failed")
            break

        h, w = frame.shape[:2]

        # 1) line detection
        line_mask = detect_line_mask(frame)
        # For display, find center x of line region globally
        ys, xs = np.where(line_mask > 0)
        if xs.size > 0:
            line_center_global = int(xs.mean())
        else:
            line_center_global = None

        # 2) YOLO inference
        results = model(frame)[0]  # first (and only) batch result

        # default action
        action = "go"

        # If no detections -> just follow line (we won't command motors here, leave to your line-following code)
        if len(results.boxes) == 0:
            # Example: you might want to tell motor to forward
            # motor.forward()
            action = "go"
        else:
            # For each detected obstacle (we can act on the most critical one; pick the widest)
            # Choose detection with largest bbox width (most blocking)
            boxes = []
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                if conf < CONF_THRESHOLD:
                    continue
                boxes.append((x1, y1, x2, y2, conf))

            if len(boxes) == 0:
                action = "go"
            else:
                # pick largest width
                boxes.sort(key=lambda b: (b[2] - b[0]), reverse=True)
                x1, y1, x2, y2, conf = boxes[0]
                obj_cy = int((y1 + y2) / 2)

                # compute left/right edges of track at obstacle vertical (best effort)
                left_edge, right_edge = compute_track_edges_at_y(line_mask, obj_cy)
                track_width = max(1, right_edge - left_edge)

                # decide
                action, details = decide_action_from_bbox(x1, x2, left_edge, right_edge, track_width)

                # annotate frame with details
                info = f"{action} conf:{conf:.2f} w_ratio:{details['obstacle_w_ratio']:.2f} L:{details['gap_left_ratio']:.2f} R:{details['gap_right_ratio']:.2f}"
                cv2.putText(frame, info, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                # draw bbox + edges
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 200), 2)
                cv2.circle(frame, (left_edge, obj_cy), 3, (0, 255, 0), -1)
                cv2.circle(frame, (right_edge, obj_cy), 3, (0, 255, 0), -1)
                cv2.line(frame, (left_edge, obj_cy - 15), (left_edge, obj_cy + 15), (0, 255, 0), 2)
                cv2.line(frame, (right_edge, obj_cy - 15), (right_edge, obj_cy + 15), (0, 255, 0), 2)

                # optionally draw track center
                if line_center_global is not None:
                    cv2.line(frame, (line_center_global, 0), (line_center_global, h), (255, 0, 0), 1)

        # ACT on the decision
        if action == "go":
            motor.forward()
            stop_alert_sent = False
        elif action == "evade_left":
            motor.left()
            stop_alert_sent = False
        elif action == "evade_right":
            motor.right()
            stop_alert_sent = False
        elif action == "stop":
            motor.stop()
            if not stop_alert_sent:
                print("[ALERT] Obstacle too large — vehicle stopped. Manual intervention required.")
                stop_alert_sent = True

        # Display line_mask overlay for debugging
        overlay = cv2.cvtColor(line_mask, cv2.COLOR_GRAY2BGR)
        overlay = cv2.resize(overlay, (w // 4, h // 4))
        frame[0:h // 4, 0:w // 4] = cv2.addWeighted(frame[0:h // 4, 0:w // 4], 0.7, overlay, 0.3, 0)

        # show
        cv2.putText(frame, f"Action:{action}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Obstacle Avoidance", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------
# --------- CLI -------------
# ----------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=MODEL_PATH, help="path to trained .pt model")
    p.add_argument("--use-csi", action="store_true", help="use Jetson CSI camera pipeline")
    p.add_argument("--device", type=int, default=0, help="fallback camera index (if not using CSI)")
    args = p.parse_args()
    main(args)
