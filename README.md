# SignSpeak AI

Isolated-sign recognition (Indian Sign Language) with speech output. No model is
included: you record the data and train it.

## Setup (Python 3.11)
    python -m venv venv
    venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt

The first run downloads the MediaPipe hand model (internet needed). gTTS also needs internet.

## Record, train, run (about 15 minutes)
    python collect.py HELLO        # repeat for YES, NO, HELP, WATER, OTHER
    python train.py
    streamlit run app.py

In the recording window press SPACE (3-second countdown), hold the sign and move
it slightly until the bar fills (200 samples), or press Q to stop early.
Record every sign at least twice in separate sessions (change lighting or person).
`python test_live.py` checks the model in a plain webcam window.
OTHER = relaxed or random hand shapes, so the app can ignore them.
Check each sign against the ISLRTC dictionary before recording.

## Architecture
    Webcam -> OpenCV -> MediaPipe (21 points per hand) -> 129 features
           -> Random Forest -> stability filter -> words -> gTTS
    Streamlit UI (Plotly charts) <-> SQLite history
