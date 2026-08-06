import cv2
from ultralytics import YOLO

model = YOLO("models/plate_detector.onnx", task="detect")

img = cv2.imread("vehicle_crop.jpg")

results = model(
    img,
    device=0,
    verbose=True,
    conf=0.05,
)

print(results[0].boxes)