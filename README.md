# Real-Time Object Detection using YOLOv8

A Python project that uses YOLOv8 and OpenCV to detect objects in real time through a webcam.

## Features
- Real-time object detection via webcam
- Displays object name and confidence score
- Color-coded bounding boxes
- Live object count on screen

## Requirements
- Python 3.7+
- Webcam

## Installation
1. Clone the repo: git clone https://github.com/yourusername/yolo_project.git
2. Create venv: python3 -m venv venv
3. Activate: source venv/bin/activate
4. Install: pip install -r requirements.txt
5. Run: python object_detection.py

## Performance Notes

- **CPU**: Expect around **5–15 FPS** depending on your processor
- **GPU (CUDA)**: Expect **30+ FPS** with a CUDA-compatible NVIDIA GPU
- To enable GPU acceleration, install the CUDA version of PyTorch:
```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
- Reducing webcam resolution can also improve FPS on low-end machines

## Contributing

Contributions are welcome! Follow these steps:

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m "Add: your message here"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

Please make sure your changes do not break existing functionality before submitting.
