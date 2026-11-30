from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.export(format="litert", imgsz=320)                       # 1. FP32 baseline
model.export(format="litert", imgsz=320, quantize="w8a32")     # 2. int8 weights only
model.export(format="litert", imgsz=320, quantize=8, data="coco128.yaml")  # 3. full int8
