"""Hand detection and feature extraction, shared by data collection and the app."""
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).parent
DATA, MODELS, REFS = ROOT / "data", ROOT / "models", ROOT / "references"
for folder in (DATA, MODELS, REFS):
    folder.mkdir(exist_ok=True)
MODEL_FILE = MODELS / "gesture_model.joblib"
TASK_FILE = MODELS / "hand_landmarker.task"
TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")


def create_detector():
    """Downloads Google's hand model on first run, then loads it."""
    if not TASK_FILE.exists():
        temp = TASK_FILE.with_suffix(".part")
        urllib.request.urlretrieve(TASK_URL, temp)
        temp.rename(TASK_FILE)
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        # Loading from bytes avoids Windows path problems
        base_options=mp.tasks.BaseOptions(model_asset_buffer=TASK_FILE.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2)
    return vision.HandLandmarker.create_from_options(options)


_last_timestamp = {}


def _timestamp(detector):
    """MediaPipe VIDEO mode needs strictly increasing timestamps per detector."""
    now = int(time.monotonic() * 1000)
    now = max(now, _last_timestamp.get(id(detector), -1) + 1)
    _last_timestamp[id(detector)] = now
    return now


def process(detector, frame):
    """Takes a RAW camera frame (do not flip it first).
    Returns (mirrored frame with dots, 129 features or None if no hand)."""
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, _timestamp(detector))
    if not result.hand_landmarks:
        return frame, None

    h, w = frame.shape[:2]
    slots = {}
    for marks, side in zip(result.hand_landmarks, result.handedness):
        name = side[0].category_name
        if name in slots:
            name = "Left" if name == "Right" else "Right"
        points = np.array([[p.x * w, p.y * h, p.z * w] for p in marks])
        slots[name] = points
        for x, y, _ in points:
            cv2.circle(frame, (int(x), int(y)), 4, (110, 200, 20), -1)

    features = np.zeros(129, dtype=np.float32)
    for start, name in ((0, "Left"), (63, "Right")):
        if name in slots:
            relative = slots[name] - slots[name][0]      # wrist becomes the origin
            scale = np.abs(relative).max() or 1          # ignore distance from camera
            features[start:start + 63] = (relative / scale).ravel()
    if len(slots) == 2:                                  # where the hands are vs each other
        size = np.abs(slots["Left"] - slots["Left"][0]).max() or 1
        features[126:] = (slots["Right"][0] - slots["Left"][0]) / size
    return frame, features
