import cv2
import time
from ultralytics import YOLO
import psutil

cap = cv2.VideoCapture(0)

model = YOLO("yolo26n.pt")
psutil.cpu_percent()

inferences = []
cpu_util = []

frames = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame, imgsz=320, verbose=False)

    inferences.append(results[0].speed['inference'])
    frames += 1
    annotated = results[0].plot()
    cv2.imshow('Video Playback', annotated)
    cpu_util.append(psutil.cpu_percent())
    # wait 25ms and check if 'q' is pressed to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

frames = cpu_util[1:] # remove warmup frame
print("cpu utilization")
print(sum(frames)/len(frames)) 
print(frames)

cap.release()
cv2.destroyAllWindows()

inferences_warm = inferences[4:]
print("inference")
print(sum(inferences_warm)/len(inferences_warm))
print(inferences_warm)

