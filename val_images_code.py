from pathlib import Path
from typing import DefaultDict
from ultralytics import YOLO 
from collections import defaultdict
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("model_path")
args = parser.parse_args()

model = YOLO(args.model_path)

#MODEL_PATH = "/Users/darshon/Desktop/elec537quantization/yolo26n.pt"
val_images_folder = Path("val_images")

file_names = ["val_images/"+f.name for f in val_images_folder.iterdir() if f.is_file()]


# model = YOLO(MODEL_PATH)

results = model(file_names, verbose=False, conf=0.01)

# print(results[1].boxes.conf)
data = []

for result in results:
    conf = result.boxes.conf.tolist()
    ids = result.boxes.cls.tolist()
    names = [result.names[id] for id in ids]    
    path = result.path
    inf_time = result.speed["inference"]

    start_idx = path.find("/")+1
    end_idx = path.rfind("_")
    obj_name = path[start_idx:end_idx]
    obj_name = obj_name.replace("_", " ")

    if obj_name in names:
        all_valid = [[pair[0], pair[1]] for pair in enumerate(names) if pair[1] == obj_name]
        confidences = [conf[pair[0]] for pair in all_valid]

        max_conf = round(max(confidences), 3)
    else:
        max_conf = 0

    pic_data_tuple = (obj_name, max_conf, path, inf_time)
    data.append(pic_data_tuple)

print(sorted(data))

def summarize(data):
    confs_by_obj = defaultdict(list)
    for obj_name, max_conf, path, inf_time in data:
        confs_by_obj[obj_name].append(max_conf)

    infs_by_obj = defaultdict(list)
    for obj_name, max_conf, path, inf_time in data:
        infs_by_obj[obj_name].append(inf_time)



    conf_summary = []
    for obj_name, confs in confs_by_obj.items():
        avg_conf = sum(confs) / len(confs)
        conf_summary.append((obj_name, avg_conf))

    inf_summary = []
    for obj_name, infs in infs_by_obj.items():
        avg_inf = sum(infs) / len(infs)
        inf_summary.append((obj_name, avg_inf))

    
    return conf_summary, inf_summary

print("---SUMMARY---")
print(args.model_path)
confs, infs = summarize(data)
print("CONFS")
print(confs)
print("INFS")
print(infs)
