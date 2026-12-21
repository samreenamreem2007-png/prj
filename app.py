
import cv2
import av
import joblib
import pandas as pd
import streamlit as st
import threading

from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase
from streamlit_autorefresh import st_autorefresh

from core import MODEL_FILE, REFS, create_detector, process
from services import LANGUAGES, query, speak, to_sentence


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SignSpeak AI",
    page_icon="🤟",
    layout="wide"
)

st.sidebar.title("🤟 SignSpeak AI")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Live Translator", "Learn", "History", "About"]
)

language = st.sidebar.selectbox(
    "Output Language",
    list(LANGUAGES)
)

slow = st.sidebar.checkbox("Slow Speech")
code = LANGUAGES[language]


# =====================================================
# LOAD MODEL AND MEDIAPIPE
# =====================================================

@st.cache_resource
def load_resources():
    model = joblib.load(MODEL_FILE)
    detector = create_detector()
    return model, detector


# =====================================================
# SPEECH FUNCTION
# =====================================================

def play(text):

    if not text.strip():
        st.warning("No text available to speak.")
        return

    try:
        audio = speak(text, code, slow)

        st.audio(
            audio,
            format="audio/mp3",
            autoplay=True
        )

    except Exception as error:
        st.error(f"Speech error: {error}")


# =====================================================
# REAL-TIME SIGN RECOGNITION PROCESSOR
# =====================================================

class SignSpeakProcessor(VideoProcessorBase):

    def __init__(self, model, detector, threshold):

        self.model = model
        self.detector = detector
        self.threshold = threshold

        self.lock = threading.Lock()

        self.words = []

        self.label = None
        self.confidence = 0.0
        self.accepted = False
        self.hand_detected = False

        self.candidate = None
        self.count = 0
        self.added = None

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        view, features = process(
            self.detector,
            image
        )

        label = None
        confidence = 0.0
        accepted = False

        hand_detected = features is not None

        if hand_detected:

            scores = self.model.predict_proba([features])[0]

            best = scores.argmax()

            label = str(self.model.classes_[best])

            confidence = float(scores[best])

            accepted = (
                confidence >= self.threshold
                and label != "OTHER"
            )

            # Terminal debugging output
            print(
                f"AI Prediction: {label} | "
                f"Confidence: {confidence:.2%}"
            )

        else:

            self.added = None

        # Stable prediction checking

        current_label = label if accepted else None

        if current_label == self.candidate:

            self.count += 1

        else:

            self.candidate = current_label
            self.count = 1

        # Add recognized word after stable frames

        if (
            current_label
            and self.count >= 12
            and current_label != self.added
        ):

            with self.lock:

                self.words.append(current_label)

            self.added = current_label

        # Update live information

        with self.lock:

            self.label = label
            self.confidence = confidence
            self.accepted = accepted
            self.hand_detected = hand_detected

        return av.VideoFrame.from_ndarray(
            view,
            format="bgr24"
        )

    def snapshot(self):

        with self.lock:

            return (
                list(self.words),
                self.label,
                self.confidence,
                self.accepted,
                self.hand_detected
            )

    def clear(self):

        with self.lock:

            self.words.clear()
            self.added = None
            self.candidate = None
            self.count = 0

    def close(self):

        # Detector is shared through Streamlit cache.
        # Do not close it here.
        pass


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.title("🤟 SignSpeak AI")

    st.subheader(
        "Real-Time Sign Language to Speech Translator"
    )

    st.write(
        "Convert trained hand gestures into text "
        "and spoken words using Artificial Intelligence."
    )

    st.info(
        "Open Live Translator, start your webcam, "
        "and perform a trained sign."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Model", "Random Forest")
    col2.metric("Hand Detection", "MediaPipe")
    col3.metric("Languages", "3")

    st.markdown("### How SignSpeak Works")

    st.write(
        "Webcam → Hand Detection → AI Prediction "
        "→ Text Translation → Speech Output"
    )


# =====================================================
# LIVE TRANSLATOR PAGE
# =====================================================

elif page == "Live Translator":

    st.title("🎥 Live Sign Language Translator")

    if not MODEL_FILE.exists():

        st.warning(
            "No trained model found. "
            "Run python train.py first."
        )

    else:

        threshold = st.slider(
            "Minimum Prediction Confidence",
            min_value=0.30,
            max_value=0.95,
            value=0.50,
            step=0.05
        )

        st.caption(
            "Hold HELLO or YES steadily in front of your webcam."
        )

        try:

            with st.spinner(
                "Loading AI model and MediaPipe detector..."
            ):

                model, detector = load_resources()

            ctx = webrtc_streamer(

                key="signspeak-camera",

                mode=WebRtcMode.SENDRECV,

                video_processor_factory=lambda: SignSpeakProcessor(
                    model,
                    detector,
                    threshold
                ),

                media_stream_constraints={
                    "video": True,
                    "audio": False
                },

                async_processing=True
            )

            # Refresh dashboard while camera is running

            if ctx.state.playing:

                st_autorefresh(
                    interval=1000,
                    key="signspeakscreenrefresh"
                )

            processor = ctx.video_processor

            st.divider()

            st.subheader("🔍 Live AI Detection")

            if processor is not None:

                (
                    words,
                    detected,
                    confidence,
                    accepted,
                    hand_detected
                ) = processor.snapshot()

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.markdown("### Hand Status")

                    if hand_detected:

                        st.success("Hand Detected")

                    else:

                        st.warning("Show your hand")

                with col2:

                    st.markdown("### AI Prediction")

                    st.title(
                        detected if detected else "Waiting..."
                    )

                with col3:

                    st.markdown("### Confidence")

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.1%}"
                    )

                if detected and not accepted:

                    st.warning(
                        "Low confidence. Try holding the sign "
                        "steadily or adjusting the threshold."
                    )

                elif accepted:

                    st.success(
                        f"Recognized sign: {detected}"
                    )

                st.divider()

                # TRANSLATED TEXT

                st.subheader("📝 Recognized Text")

                sentence = to_sentence(words, code)

                if sentence:

                    st.success(sentence)

                else:

                    st.info(
                        "Your translated text will appear here "
                        "after a sign is recognized."
                    )

                # BUTTONS

                col1, col2, col3 = st.columns(3)

                with col1:

                    if st.button(
                        "🔊 Speak Text",
                        width="stretch"
                    ):

                        play(sentence)

                with col2:

                    if st.button(
                        "🗑️ Clear Text",
                        width="stretch"
                    ):

                        processor.clear()
                        st.rerun()

                with col3:

                    if st.button(
                        "💾 Save History",
                        width="stretch"
                    ):

                        if sentence:

                            query(
                                """
                                INSERT INTO history(language, text)
                                VALUES (?, ?)
                                """,
                                (language, sentence)
                            )

                            st.success(
                                "Translation saved successfully!"
                            )

                        else:

                            st.warning(
                                "No translated text to save."
                            )

            else:

                st.info(
                    "Waiting for webcam connection and AI processor."
                )

        except Exception as error:

            st.error(
                f"AI initialization error: {error}"
            )

            st.exception(error)


# =====================================================
# LEARN PAGE
# =====================================================

elif page == "Learn":

    st.title("📚 Learn Sign Language")

    st.write(
        "Practise the signs included in your training dataset."
    )

    text = st.text_area(
        "Enter text to hear"
    )

    if st.button("🔊 Speak Text"):

        play(text)

    st.markdown("### Your Sign References")

    images = sorted(
        REFS.glob("*.jpg")
    )

    if not images:

        st.info(
            "Collect signs to create reference images."
        )

    for i in range(0, len(images), 4):

        columns = st.columns(4)

        for column, image in zip(
            columns,
            images[i:i + 4]
        ):

            column.image(
                str(image),
                caption=image.stem,
                width="stretch"
            )


# =====================================================
# HISTORY PAGE
# =====================================================

elif page == "History":

    st.title("📜 Translation History")

    if st.button("Clear History"):

        query("DELETE FROM history")

        st.success("History cleared.")

    rows = query(
        """
        SELECT time, language, text
        FROM history
        ORDER BY time DESC
        """
    )

    st.dataframe(

        pd.DataFrame(
            rows,
            columns=["Time", "Language", "Text"]
        ),

        hide_index=True,
        width="stretch"
    )


# =====================================================
# ABOUT PAGE
# =====================================================

else:

    st.title("About SignSpeak AI")

    st.write(
        "SignSpeak uses MediaPipe for hand landmark detection "
        "and Random Forest for gesture classification."
    )

    st.markdown("### Technologies")

    st.write("""
    - Python
    - OpenCV
    - MediaPipe
    - NumPy
    - Scikit-learn
    - Streamlit
    - WebRTC
    - Text-to-Speech
    """)

    st.info(
        "This prototype recognizes trained isolated signs. "
        "It is not yet a complete Indian Sign Language translator."
    )
