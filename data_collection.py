import cv2
import os

# ---- edit these ----
CLASSES = ["cup", "orange", "cell phone", "book"]   # must match model.names spelling
OUT_DIR = "val_images"
# --------------------

os.makedirs(OUT_DIR, exist_ok=True)   # create the folder if it doesn't exist

def next_index(label):
    """Find the next unused number for this label, e.g. cup_07 if cup_01..06 exist."""
    prefix = label.replace(" ", "_") + "_"
    nums = [int(f[len(prefix):-4]) for f in os.listdir(OUT_DIR)
            if f.startswith(prefix) and f.endswith(".jpg")]
    return max(nums, default=0) + 1

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # draw the key guide on a COPY so the saved photo stays clean
    preview = frame.copy()
    for i, c in enumerate(CLASSES):
        count = next_index(c) - 1
        cv2.putText(preview, f"{i+1}: {c} ({count})", (10, 25 + 25*i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("capture - number key to save, q to quit", preview)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if ord("1") <= key < ord("1") + len(CLASSES):
        label = CLASSES[key - ord("1")]
        name = f"{label.replace(' ', '_')}_{next_index(label):02d}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, name), frame)   # save the clean frame
        print("saved", name)

cap.release()
cv2.destroyAllWindows()
