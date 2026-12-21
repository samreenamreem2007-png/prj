"""Train and evaluate. The newest recording of each sign is held out for testing."""
import json
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from core import DATA, MODEL_FILE, MODELS

sessions = {}
for path in sorted(DATA.glob("*.npy")):
    sessions.setdefault(path.stem.split("__")[0], []).append(np.load(path))

if len(sessions) < 2 or any(len(s) < 2 for s in sessions.values()):
    sys.exit("Need at least 2 signs, each recorded in at least 2 separate sessions.")


def join(pick):
    X, y = [], []
    for label, recordings in sessions.items():
        for block in pick(recordings):
            X.extend(block)
            y.extend([label] * len(block))
    return np.array(X), np.array(y)


X_train, y_train = join(lambda r: r[:-1])
X_test, y_test = join(lambda r: r[-1:])
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)
predicted = model.predict(X_test)

print("Signs:", ", ".join(f"{k} ({len(v)} sessions)" for k, v in sessions.items()))
report = classification_report(y_test, predicted, zero_division=0)
report += f"\nAccuracy on newest (unseen) sessions: {(predicted == y_test).mean():.1%}\n"
print(report)
(MODELS / "report.txt").write_text(report)

# Metrics for the app's Model Insights page
labels = sorted(sessions)
details = classification_report(y_test, predicted, zero_division=0, output_dict=True)
metrics = {
    "accuracy": float((predicted == y_test).mean()),
    "labels": labels,
    "per_class": {label: details[label] for label in labels if label in details},
    "confusion": confusion_matrix(y_test, predicted, labels=labels).tolist(),
    "train_samples": int(len(y_train)),
    "test_samples": int(len(y_test)),
    "trained_at": time.strftime("%Y-%m-%d %H:%M"),
}
(MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
ConfusionMatrixDisplay.from_predictions(y_test, predicted, xticks_rotation=45)
plt.tight_layout()
plt.savefig(MODELS / "confusion_matrix.png", dpi=150)

X_all, y_all = join(lambda r: r)
joblib.dump(model.fit(X_all, y_all), MODEL_FILE)
print(f"Model saved to {MODEL_FILE}")
