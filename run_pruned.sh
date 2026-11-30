#!/bin/bash
# Export pruned model to TFLite, run it on the Pi, pull the results back.
set -e
PI=darshon@10.0.0.192

echo "== 1. exporting pruned .pt to .tflite (FP32, imgsz 320)"
uv run python -c "from ultralytics import YOLO; YOLO('yolo26n_pruned30.pt').export(format='litert', imgsz=320)"
ls -l yolo26n.tflite yolo26n_pruned30.tflite

echo "== 2. copying to the Pi"
scp yolo26n_pruned30.tflite $PI:~/

echo "== 3. running val script on the Pi"
ssh $PI 'source ~/yolo-env/bin/activate && python3 val_images_code.py yolo26n_pruned30.tflite > pruned30_tflite_result.txt 2>&1'

echo "== 4. pulling results back"
scp $PI:~/pruned30_tflite_result.txt .
tail -6 pruned30_tflite_result.txt
