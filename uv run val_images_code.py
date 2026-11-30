from pathlib import Path
from ultralytics import YOLO 

MODEL_PATH = "/Users/darshon/Desktop/elec537quantization/yolo26n.pt"
val_images_folder = Path("/Users/darshon/Desktop/elec537quantization/val_images")

file_names = ["val_images/"+f.name for f in val_images_folder.iterdir() if f.is_file()]


model = YOLO(MODEL_PATH)

results = model(file_names)

print(results[1].probs)
