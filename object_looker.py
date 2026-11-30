import cv2, time

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

times = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t0 = time.perf_counter()
    # results = model(frame)   # time only the model call
    times.append((time.perf_counter() - t0) * 1000)
