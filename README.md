# SignSpeak AI

Isolated-sign recognition (Indian Sign Language) with speech output. No model is
included: you record the data and train it.

## Setup (Python 3.11)
    python -m venv venv
    venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt

The first run downloads the MediaPipe hand model (internet needed). gTTS also needs internet.

## Record, train, run
    python collect.py HELLO        # repeat for YES, NO, HELP, WATER, OTHER
    python train.py
    streamlit run app.py

Record every sign at least twice in separate sessions (change lighting or person).
OTHER = relaxed or random hand shapes, so the app can ignore them.
Check each sign against the ISLRTC dictionary before recording.

## Architecture
    Webcam -> OpenCV -> MediaPipe (21 points per hand) -> 129 features
           -> Random Forest -> stability filter -> words -> gTTS
    Streamlit UI <-> SQLite history
