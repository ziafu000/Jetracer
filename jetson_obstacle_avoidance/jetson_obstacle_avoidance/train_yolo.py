import subprocess
import sys  # cần import sys để lấy python exe đúng

def train_yolov5():
    # Thư mục chứa code YOLOv5 (nơi có file train.py)
    yolov5_dir = r"D:/Jetracer/jetson_obstacle_avoidance/jetson_obstacle_avoidance/yolov5"

    # Đường dẫn file data.yaml
    data_yaml = r"D:/Jetracer/jetson_obstacle_avoidance/jetson_obstacle_avoidance/dataset/Black_line.v2i.yolov5pytorch/data.yaml"

    # Đường dẫn file weights ban đầu
    weights_path = "yolov5s.pt"

    device = "cpu"
    print("⚠️ Training YOLOv5 on CPU")

    # Lấy python executable của môi trường ảo hiện tại
    venv_python = sys.executable

    # Lệnh train tối ưu cho CPU + RAM 16GB
    command = [
        venv_python,
        "train.py",
        "--img", "416",          # Kích thước ảnh nhỏ để tiết kiệm RAM
        "--batch", "5",          # Batch size vừa đủ với RAM 16GB
        "--epochs", "50",        # Số epoch train
        "--data", data_yaml,     # File data.yaml cho line đen
        "--weights", weights_path,   # Sử dụng pretrained weights yolov5s.pt
        "--device", device,
        "--workers", "4",        # Giảm số worker để tiết kiệm RAM
        "--project", "runs/train",
        "--name", "black-line-detector-cpu"  # Tên experiment để dễ quản lý
    ]

    # Chạy lệnh trong thư mục YOLOv5
    subprocess.run(command, cwd=yolov5_dir)

if __name__ == "__main__":
    train_yolov5()
