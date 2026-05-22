#!/usr/bin/env python3
import cv2
import numpy as np
from jetcam.csi_camera import CSICamera

# ======= Khởi tạo camera CSI =======
camera = CSICamera(width=224, height=224, capture_fps=30)

# ======= Hàm xử lý ảnh để phát hiện 2 line màu đen =======
def detect_black_lines(frame):
    # Resize nếu cần
    frame = cv2.resize(frame, (224, 224))
def detect_black_lines(frame):
    # Resize nếu cần
    frame = cv2.resize(frame, (224, 224))

    # Chỉ lấy nửa dưới của ảnh
    half_frame = frame[112:224, :]

    # Chuyển sang ảnh xám
    gray = cv2.cvtColor(half_frame, cv2.COLOR_BGR2GRAY)

    # Làm mờ ảnh để giảm nhiễu
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Ngưỡng hóa ảnh để phát hiện vùng đen
    _, binary = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)

    # Tìm các đường viền (contours) trong ảnh nhị phân
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Vẽ contours lên nửa dưới của ảnh gốc
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 200:
            cv2.drawContours(half_frame, [cnt], -1, (0, 255, 0), 2)

    # Ghép nửa dưới đã vẽ vào nửa trên (giữ nguyên nửa trên)
    result_frame = frame.copy()
    result_frame[112:224, :] = half_frame

    # Tạo ảnh nhị phân full size để hiển thị
    binary_full = np.zeros_like(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    binary_full[112:224, :] = binary

    return result_frame, binary_full
    # Chuyển sang ảnh xám
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Làm mờ ảnh để giảm nhiễu
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Ngưỡng hóa ảnh để phát hiện vùng đen
    _, binary = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)

    # Tìm các đường viền (contours) trong ảnh nhị phân
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Vẽ contours lên ảnh gốc
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 200:  # lọc các đường viền nhỏ không phải là line
            cv2.drawContours(frame, [cnt], -1, (0, 255, 0), 2)

    return frame, binary

# ======= Vòng lặp chính =======
print("Nhấn 'q' để thoát")

while True:
    # Đọc ảnh từ camera
    frame = camera.read()

    # Xử lý ảnh
    result_frame, binary_view = detect_black_lines(frame)

    # Hiển thị kết quả
    cv2.imshow("Detected Black Lines", result_frame)
    cv2.imshow("Binary Threshold", binary_view)

    # Nhấn 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()