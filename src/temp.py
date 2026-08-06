from ultralytics import YOLO

model = YOLO("models/plate_detector.pt")

model.export(
    format="onnx",
    imgsz=640,
    opset=17,
    simplify=True,
    dynamic=True,
)