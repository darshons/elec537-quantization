# ELEC 537 Assignment 3: Embedded object detection on Raspberry Pi

YOLO26n on a Raspberry Pi with the camera, then post-training quantization (LiteRT w8a32 and full int8) and L1 unstructured pruning.

| file | what it does |
| --- | --- |
| `model.py` | live camera detection on the Pi, logs inference time and CPU utilization |
| `data_collection.py` | captures labeled validation photos from the camera |
| `model_quantizing.py` | exports FP32, w8a32 and full int8 LiteRT models (imgsz 320) |
| `val_images_code.py` | runs a model on the validation set, reports per-class confidence and inference time |
| `bonus.py` | L1 unstructured pruning of every Conv2d layer, saves the pruned model |
| `run_pruned.sh` | exports the pruned model to LiteRT, runs it on the Pi, pulls results back |
| `*_result.txt` | raw evaluation output for each model |

| `val_images/` | the 31 validation photos (8 book, 8 cell phone, 8 cup, 7 orange) |
| `detection_frames/` | example live detections on the Pi |
| `screenshots/` | Pi terminal output for inference time, CPU utilization and model size |
