from ultralytics import YOLO

model = YOLO("models/wider_yolo11n_best.pt")

model.export(
    format="onnx",
    imgsz=640,
    opset=12,
    simplify=True
)