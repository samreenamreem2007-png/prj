import cv2
import joblib
import numpy as np
from core import MODEL_FILE, create_detector, process

model = joblib.load(MODEL_FILE)

print("Loaded classes:", model.classes_)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot open webcam")
    raise SystemExit

previous_label = ""

try:
    with create_detector() as detector:
        while True:
            success, frame = camera.read()

            if not success:
                break

            view, features = process(detector, frame)

            if features is not None:
                probabilities = model.predict_proba(
                    features.reshape(1, -1)
                )[0]

                index = np.argmax(probabilities)
                label = model.classes_[index]
                confidence = probabilities[index] * 100

                cv2.putText(
                    view,
                    f"Prediction: {label}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    view,
                    f"Confidence: {confidence:.2f}%",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                if label != previous_label:
                    print(
                        f"Prediction: {label} | "
                        f"Confidence: {confidence:.2f}%"
                    )
                    previous_label = label
            else:
                cv2.putText(
                    view,
                    "No hand detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("SignSpeak - Webcam Test", view)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
