"""Record training data.  Usage: python collect.py HELLO"""
import sys
import time

import cv2
import numpy as np

from core import DATA, REFS, create_detector, process

if len(sys.argv) < 2:
    sys.exit("Usage: python collect.py LABEL [number_of_samples]")
label = sys.argv[1].upper()
target = int(sys.argv[2]) if len(sys.argv) > 2 else 200

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    sys.exit("Webcam not available. Close other apps and check camera permission.")

samples, recording, last = [], False, 0
try:
    with create_detector() as detector:
        while len(samples) < target:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the webcam.")
                break
            clean = cv2.flip(frame, 1)
            view, features = process(detector, clean)
            if recording and features is not None and time.time() - last > 0.08:
                if not samples:
                    cv2.imwrite(str(REFS / f"{label}.jpg"), clean)
                samples.append(features)
                last = time.time()
            text = f"{label} {len(samples)}/{target}  SPACE=start/pause  Q=quit"
            cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("Collect", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()

if samples:
    path = DATA / f"{label}__{int(time.time())}.npy"
    np.save(path, np.array(samples))
    print(f"Saved {len(samples)} samples to {path}")
