"""Record training data.  Usage: python collect.py HELLO [number_of_samples]

SPACE = start/pause (3-second countdown before recording), Q = quit and save.
"""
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

GREEN, RED, YELLOW, WHITE = (80, 200, 60), (60, 60, 230), (0, 210, 255), (255, 255, 255)
samples, start_at, last = [], None, 0.0


def banner(view, text, color, y=32, scale=0.7):
    cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


try:
    with create_detector() as detector:
        while len(samples) < target:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the webcam.")
                break
            # Raw frame goes in: process() mirrors it, exactly like the app does.
            view, features = process(detector, frame)
            now = time.time()
            recording = start_at is not None and now >= start_at

            if recording and features is not None and now - last > 0.08:
                if not samples:
                    cv2.imwrite(str(REFS / f"{label}.jpg"), cv2.flip(frame, 1))
                samples.append(features)
                last = now

            h, w = view.shape[:2]
            done = int(w * len(samples) / target)
            cv2.rectangle(view, (0, h - 14), (w, h), (40, 40, 40), -1)
            cv2.rectangle(view, (0, h - 14), (done, h), GREEN, -1)

            banner(view, f"Sign: {label}   {len(samples)}/{target}", WHITE)
            if start_at is None:
                banner(view, "Press SPACE to start, Q to quit", YELLOW, 64, 0.6)
            elif not recording:
                banner(view, f"Get ready... {int(start_at - now) + 1}", YELLOW, 64, 0.9)
            elif features is None:
                banner(view, "No hand detected - show your hand", RED, 64, 0.6)
            else:
                banner(view, "RECORDING - vary angle slightly", GREEN, 64, 0.6)

            cv2.imshow("SignSpeak - Collect", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                start_at = None if start_at is not None else now + 3
            elif key == ord("q"):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()

if samples:
    path = DATA / f"{label}__{int(time.time())}.npy"
    np.save(path, np.array(samples))
    print(f"Saved {len(samples)} samples to {path}")
else:
    print("Nothing recorded.")
