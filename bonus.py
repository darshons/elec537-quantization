import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

AMOUNT = 0.3  # fraction of weights to zero out in each Conv2d layer

model = YOLO("yolo26n.pt")

# go into each Conv2d layer, zero out the smallest-magnitude weights, make it permanent
for module in model.model.modules():
    if isinstance(module, torch.nn.Conv2d):
        prune.l1_unstructured(module, name="weight", amount=AMOUNT)
        prune.remove(module, "weight")

# save as a new pruned model
out_path = f"yolo26n_pruned{int(AMOUNT * 100)}.pt"
model.save(out_path)
print("saved", out_path)
