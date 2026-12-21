"""SignSpeak AI - Streamlit app.  Run: streamlit run app.py"""
import json
import threading
from collections import Counter, deque
from datetime import date

import av
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import charts
from core import DATA, MODEL_FILE, MODELS, REFS, create_detector, process
from services import LANGUAGES, PHRASES, query, speak, to_sentence

STABLE_FRAMES = 12          # frames a sign must be held before it is added
HISTORY_FRAMES = 90         # frames shown in the live confidence chart
RTC_CONFIG = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
METRICS_FILE = MODELS / "metrics.json"

st.set_page_config(page_title="SignSpeak AI", page_icon="🤟", layout="wide")

# =====================================================
# STYLE
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {font-family: 'Inter', 'Segoe UI', sans-serif;}
.block-container {padding-top: 1.6rem; max-width: 1250px;}
header[data-testid="stHeader"] {background: transparent;}
h1, h2, h3 {letter-spacing: -.02em;}

/* Sidebar */
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0B4F4A 0%, #0F766E 100%);}
[data-testid="stSidebar"] * {color: #ECFDF9;}
[data-testid="stSidebar"] [data-baseweb="select"] * {color: #12302D;}
[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.2);}
.brand {font-size: 1.5rem; font-weight: 800; margin-bottom: .2rem;}
.brand-sub {opacity: .75; font-size: .85rem; margin-bottom: 1rem;}
.pill {display: inline-block; padding: .3rem .8rem; border-radius: 999px; font-size: .85rem;
       font-weight: 600; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.3);}

/* Hero */
.hero {background: radial-gradient(circle at 85% 20%, #2DD4BF 0%, transparent 40%),
                   linear-gradient(135deg, #0B4F4A 0%, #0F766E 55%, #14B8A6 100%);
       color: white; padding: 2.4rem 2.6rem; border-radius: 22px; margin-bottom: 1.4rem;
       box-shadow: 0 12px 30px rgba(15,118,110,.25);}
.hero h1 {color: white; margin: 0 0 .4rem 0; font-size: 2.6rem; font-weight: 800;}
.hero p {color: #D5FBF4; margin: 0; font-size: 1.1rem; max-width: 640px;}
.hero .tag {display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
            padding: .25rem .8rem; font-size: .8rem; font-weight: 600; margin-bottom: .8rem;}
.page-title {font-size: 2rem; font-weight: 800; color: #12302D; margin-bottom: .1rem;}
.page-sub {color: #5B7A76; margin-bottom: 1.2rem;}

/* Cards */
.card {background: white; border: 1px solid #DCEDEA; border-radius: 16px; padding: 1.1rem 1.25rem;
       box-shadow: 0 2px 10px rgba(15,118,110,.06); height: 100%; transition: transform .15s, box-shadow .15s;}
.card:hover {transform: translateY(-2px); box-shadow: 0 8px 20px rgba(15,118,110,.12);}
.card .icon {font-size: 1.4rem;}
.card .label {color: #5B7A76; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.card .value {color: #12302D; font-size: 1.9rem; font-weight: 800; line-height: 1.2;}
.card .sub {color: #8AA5A1; font-size: .82rem;}

.prediction {font-size: 3rem; font-weight: 800; color: #0F766E; line-height: 1.1; margin: .3rem 0 .6rem;}
.muted {color: #8AA5A1;}
.chip {display: inline-block; background: #E6F4F1; color: #0F766E; border: 1px solid #B8E3DB;
       border-radius: 999px; padding: .2rem .75rem; margin: .15rem; font-weight: 600; font-size: .85rem;}
.chip.on {background: #0F766E; color: white; border-color: #0F766E;}
.sentence {background: white; border: 1px solid #DCEDEA; border-left: 6px solid #0F766E; border-radius: 14px;
           padding: 1.1rem 1.3rem; font-size: 1.7rem; font-weight: 600; min-height: 4rem; color: #12302D;}
.step {display: flex; gap: .7rem; align-items: center; background: white; border: 1px solid #DCEDEA;
       border-radius: 12px; padding: .7rem 1rem; margin-bottom: .5rem;}
.step.done {background: #F0FAF8; border-color: #B8E3DB;}
.flow {display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; font-weight: 600;}
.flow span.box {background: white; border: 1px solid #DCEDEA; border-radius: 10px; padding: .5rem .9rem;}
.flow span.arrow {color: #14B8A6;}
.stButton button, .stDownloadButton button {border-radius: 10px; font-weight: 600;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px;}
</style>
""", unsafe_allow_html=True)


def card(icon, label, value, sub=""):
    st.markdown(f'<div class="card"><div class="icon">{icon}</div><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>',
                unsafe_allow_html=True)


def plot(fig):
    st.plotly_chart(fig, width="stretch", config=charts.CONFIG)


# =====================================================
# RESOURCES (reload automatically after re-training)
# =====================================================

@st.cache_resource
def _load_model(mtime):
    return joblib.load(MODEL_FILE)


def get_model():
    return _load_model(MODEL_FILE.stat().st_mtime) if MODEL_FILE.exists() else None


@st.cache_data
def _load_metrics(mtime):
    return json.loads(METRICS_FILE.read_text())


def get_metrics():
    return _load_metrics(METRICS_FILE.stat().st_mtime) if METRICS_FILE.exists() else None


@st.cache_data
def _data_summary(stamp):
    rows = {}
    for name, _ in stamp:
        label = name.split("__")[0]
        sessions, samples = rows.get(label, (0, 0))
        rows[label] = (sessions + 1, samples + np.load(DATA / name, mmap_mode="r").shape[0])
    return pd.DataFrame([(k, s, n) for k, (s, n) in sorted(rows.items())],
                        columns=["Sign", "Sessions", "Samples"])


def data_summary():
    files = sorted(DATA.glob("*.npy"))
    return _data_summary(tuple((f.name, f.stat().st_mtime) for f in files))


model = get_model()
signs = [str(c) for c in model.classes_ if c != "OTHER"] if model is not None else []

# =====================================================
# SIDEBAR
# =====================================================

PAGES = {"🏠 Home": "Home", "🎥 Live Translator": "Live", "📚 Learn": "Learn",
         "📊 Model Insights": "Insights", "📜 History": "History", "ℹ️ About": "About"}

st.sidebar.markdown('<div class="brand">🤟 SignSpeak AI</div>'
                    '<div class="brand-sub">Sign language → text → speech</div>',
                    unsafe_allow_html=True)
page = PAGES[st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")]
st.sidebar.divider()
language = st.sidebar.selectbox("🌐 Output language", list(LANGUAGES))
slow = st.sidebar.toggle("🐢 Slow speech")
code = LANGUAGES[language]
st.sidebar.divider()
status = f"🟢 Model ready · {len(signs)} signs" if model is not None else "🟡 No model trained yet"
st.sidebar.markdown(f'<span class="pill">{status}</span>', unsafe_allow_html=True)


def play(text):
    """Stores audio in the session so the auto-refresh does not cut it off."""
    if not text.strip():
        st.warning("No text available to speak.")
        return
    try:
        st.session_state.audio = speak(text, code, slow)
    except Exception as error:
        st.error(f"Speech error (gTTS needs internet): {error}")


def audio_player():
    if st.session_state.get("audio"):
        st.audio(st.session_state.audio, format="audio/mp3", autoplay=True)


# =====================================================
# REAL-TIME PROCESSOR
# =====================================================

class SignSpeakProcessor(VideoProcessorBase):
    def __init__(self, model, threshold):
        self.model = model
        self.threshold = threshold
        self.detector = create_detector()        # one per stream: thread-safe
        self.detector_lock = threading.Lock()
        self.closed = False
        self.lock = threading.Lock()
        self.words = []
        self.history = deque([0.0] * HISTORY_FRAMES, maxlen=HISTORY_FRAMES)
        self.label, self.confidence = None, 0.0
        self.accepted = self.hand_detected = False
        self.candidate, self.count, self.added = None, 0, None

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        with self.detector_lock:
            if self.closed:
                return frame
            view, features = process(self.detector, image)

        label, confidence, accepted = None, 0.0, False
        if features is not None:
            scores = self.model.predict_proba([features])[0]
            best = int(scores.argmax())
            label = str(self.model.classes_[best])
            confidence = float(scores[best])
            accepted = confidence >= self.threshold and label != "OTHER"
        else:
            self.added = None                     # hand left: same sign may repeat

        current = label if accepted else None
        if current == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = current, 1

        with self.lock:
            if current and self.count >= STABLE_FRAMES and current != self.added:
                self.words.append(current)
                self.added = current
            self.label, self.confidence = label, confidence
            self.accepted, self.hand_detected = accepted, features is not None
            self.history.append(confidence)

        if label:
            color = (60, 180, 20) if accepted else (0, 170, 255)
            text = f"{label} {confidence:.0%}"
            cv2.putText(view, text, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
            cv2.putText(view, text, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
        return av.VideoFrame.from_ndarray(view, format="bgr24")

    def snapshot(self):
        with self.lock:
            hold = min(self.count / STABLE_FRAMES, 1.0) if self.candidate else 0.0
            return dict(words=list(self.words), label=self.label, confidence=self.confidence,
                        accepted=self.accepted, hand=self.hand_detected, hold=hold,
                        history=list(self.history))

    def clear(self):
        with self.lock:
            self.words.clear()
            self.added, self.candidate, self.count = None, None, 0

    def undo(self):
        with self.lock:
            if self.words:
                self.words.pop()
            self.added = None

    def on_ended(self):
        with self.detector_lock:
            if not self.closed:
                self.closed = True
                self.detector.close()


# =====================================================
# HOME
# =====================================================

if page == "Home":
    st.markdown('<div class="hero"><div class="tag">Indian Sign Language · AI prototype</div>'
                '<h1>🤟 SignSpeak AI</h1>'
                '<p>Recognise hand signs from your webcam in real time and hear them spoken '
                'in English, Hindi or Telugu.</p></div>', unsafe_allow_html=True)

    summary = data_summary()
    metrics = get_metrics()
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("✋", "Signs trained", len(signs), "excluding OTHER")
    with c2: card("🎬", "Recordings", int(summary["Sessions"].sum()) if len(summary) else 0,
                  f'{int(summary["Samples"].sum()) if len(summary) else 0:,} samples')
    with c3: card("🎯", "Accuracy", f'{metrics["accuracy"]:.0%}' if metrics else "—",
                  "on an unseen session")
    with c4: card("🌐", "Languages", len(LANGUAGES), " · ".join(LANGUAGES))

    st.write("")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### 🚀 Getting started")
        enough = len(summary) >= 2 and bool((summary["Sessions"] >= 2).all())
        steps = [
            (len(summary) > 0, "Record signs: <code>python collect.py HELLO</code>"),
            (enough, "Record every sign <b>twice</b>, in separate sessions"),
            (model is not None, "Train: <code>python train.py</code>"),
            (model is not None, "Open <b>Live Translator</b> and start signing"),
        ]
        for done, text in steps:
            st.markdown(f'<div class="step {"done" if done else ""}">'
                        f'<span>{"✅" if done else "⬜"}</span><span>{text}</span></div>',
                        unsafe_allow_html=True)
    with right:
        if len(summary):
            plot(charts.bar(summary, "Sign", "Samples", "Training samples per sign", height=300))
        else:
            st.markdown("### 📈 Training data")
            st.info("Charts appear here once you record your first sign.")

    st.markdown("### ⚙️ How it works")
    flow = ["📷 Webcam", "✋ MediaPipe landmarks", "🧮 129 features", "🌲 Random Forest",
            "⏱️ Stability filter", "📝 Text", "🔊 Speech"]
    st.markdown('<div class="flow">' + '<span class="arrow">➜</span>'.join(
        f'<span class="box">{s}</span>' for s in flow) + '</div>', unsafe_allow_html=True)


# =====================================================
# LIVE TRANSLATOR
# =====================================================

elif page == "Live":
    page_header("🎥 Live Translator", "Press START, allow the camera, and hold a sign steady.")

    if model is None:
        st.warning("No trained model found. Record signs with `python collect.py SIGN`, "
                   "then run `python train.py`. See the Home page.")
        st.stop()

    with st.expander("⚙️ Settings"):
        threshold = st.slider("Minimum confidence", 0.30, 0.95, 0.60, 0.05,
                              help="Predictions below this are ignored.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            ctx = webrtc_streamer(
                key="signspeak-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=lambda: SignSpeakProcessor(model, threshold),
                media_stream_constraints={"video": True, "audio": False},
                rtc_configuration=RTC_CONFIG,
                async_processing=True,
            )
            st.caption("💡 Lower your hand between signs to repeat the same word.")

    if ctx.state.playing:
        st_autorefresh(interval=700, key="signspeak-refresh")

    processor = ctx.video_processor
    if processor is not None:
        processor.threshold = threshold        # slider works while running

    words = []
    with right:
        with st.container(border=True):
            st.markdown("**🔍 Live detection**")
            if processor is None:
                st.markdown('<div class="prediction muted">Camera off</div>', unsafe_allow_html=True)
                st.caption("Press **START** to begin.")
            else:
                snap = processor.snapshot()
                words = snap["words"]
                if not snap["hand"]:
                    st.markdown('<div class="prediction muted">Show your hand ✋</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="prediction">{snap["label"] or "…"}</div>',
                                unsafe_allow_html=True)
                    if snap["accepted"]:
                        st.progress(snap["hold"], text="Hold steady…" if snap["hold"] < 1 else "Added ✔")
                    elif snap["label"] == "OTHER":
                        st.caption("Not a known sign.")
                    else:
                        st.caption("Low confidence: hold the sign steadily.")
                plot(charts.confidence_line(snap["history"], threshold))

            current = (snap["label"] if processor is not None and snap["accepted"] else None)
            st.markdown("**Known signs**")
            st.markdown(" ".join(f'<span class="chip {"on" if s == current else ""}">{s}</span>'
                                 for s in signs), unsafe_allow_html=True)

    st.markdown("#### 📝 Translation")
    sentence = to_sentence(words, code)
    st.markdown(f'<div class="sentence">{sentence or "<span class=muted>Recognised words appear here…</span>"}</div>',
                unsafe_allow_html=True)
    st.write("")

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("🔊 Speak", width="stretch", type="primary"):
        play(sentence)
    if b2.button("↩️ Undo last", width="stretch", disabled=not words):
        processor.undo()
        st.rerun()
    if b3.button("🗑️ Clear", width="stretch", disabled=not words):
        processor.clear()
        st.rerun()
    if b4.button("💾 Save", width="stretch", disabled=not words):
        query("INSERT INTO history(language, text) VALUES (?, ?)", (language, sentence))
        st.toast("Saved to history ✅")
    audio_player()


# =====================================================
# LEARN
# =====================================================

elif page == "Learn":
    page_header("📚 Learn the Signs", "Reference photos are captured automatically when you record each sign.")

    images = sorted(REFS.glob("*.jpg"))
    if not images:
        st.info("No reference images yet. Record a sign with `python collect.py HELLO`.")
    for i in range(0, len(images), 4):
        for column, image in zip(st.columns(4), images[i:i + 4]):
            meaning = PHRASES.get(image.stem, {}).get(code, image.stem.lower())
            with column.container(border=True):
                st.image(str(image), width="stretch")
                st.markdown(f"**{image.stem}** · {meaning}")
                if st.button("🔊 Hear it", key=f"hear-{image.stem}", width="stretch"):
                    play(meaning)

    st.markdown("### 🗣️ Type and listen")
    with st.container(border=True):
        text = st.text_area("Enter text", placeholder="Type anything to hear it spoken…",
                            label_visibility="collapsed")
        if st.button("🔊 Speak text", type="primary"):
            play(text)
    audio_player()


# =====================================================
# MODEL INSIGHTS
# =====================================================

elif page == "Insights":
    page_header("📊 Model Insights",
                "How well the model recognises each sign, tested on the newest recording it never saw.")
    metrics = get_metrics()
    if metrics is None:
        st.info("No evaluation yet. Run `python train.py` to see accuracy charts here.")
        st.stop()

    per_class = pd.DataFrame(metrics["per_class"]).T.reset_index()
    per_class.columns = ["Sign", "Precision", "Recall", "F1", "Support"]
    best = per_class.loc[per_class["F1"].idxmax()]
    worst = per_class.loc[per_class["F1"].idxmin()]

    c1, c2, c3, c4 = st.columns(4)
    with c1: card("🎯", "Accuracy", f'{metrics["accuracy"]:.1%}', "unseen session")
    with c2: card("🏆", "Best sign", best["Sign"], f'F1 {best["F1"]:.0%}')
    with c3: card("⚠️", "Needs work", worst["Sign"], f'F1 {worst["F1"]:.0%}')
    with c4: card("🧪", "Samples", f'{metrics["train_samples"]:,}',
                  f'train · {metrics["test_samples"]:,} test')
    st.caption(f'Last trained {metrics["trained_at"]}')

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        plot(charts.bar(per_class, "Sign", "F1", "F1 score per sign", height=420, percent=True))
    with right, st.container(border=True):
        plot(charts.confusion(metrics["confusion"], metrics["labels"]))

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        summary = data_summary()
        if len(summary):
            plot(charts.bar(summary, "Sign", "Samples", "Training samples per sign", height=320))
    with right, st.container(border=True):
        st.markdown("**Detailed scores**")
        st.dataframe(per_class, hide_index=True, width="stretch", column_config={
            c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
            for c in ("Precision", "Recall", "F1")} | {
            "Support": st.column_config.NumberColumn("Test samples", format="%d")})

    st.info("💡 A weak sign? Record one more session of it in different lighting, "
            "then run `python train.py` again.")


# =====================================================
# HISTORY
# =====================================================

elif page == "History":
    page_header("📜 Translation History", "Everything you saved from the Live Translator.")
    rows = query("SELECT time, language, text FROM history ORDER BY time DESC")
    df = pd.DataFrame(rows, columns=["Time", "Language", "Text"])

    if df.empty:
        st.info("No saved translations yet. Use **💾 Save** on the Live Translator page.")
        st.stop()

    df["Day"] = pd.to_datetime(df["Time"]).dt.date
    words = Counter(w for text in df["Text"] for w in text.split())
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("💬", "Saved", len(df), "translations")
    with c2: card("📅", "Today", int((df["Day"] == date.today()).sum()), "translations")
    with c3: card("🔤", "Words", sum(words.values()), f"{len(words)} unique")
    with c4: card("🌐", "Top language", df["Language"].mode()[0])

    st.write("")
    per_day = df.groupby("Day").size().reset_index(name="Translations")
    per_day["Day"] = per_day["Day"].astype(str)
    top = pd.DataFrame(words.most_common(8), columns=["Word", "Count"])
    by_lang = df["Language"].value_counts().reset_index()
    by_lang.columns = ["Language", "Translations"]

    a, b, c = st.columns([2, 1.3, 1.3], gap="medium")
    with a, st.container(border=True):
        plot(charts.bar(per_day, "Day", "Translations", "Translations per day", height=300))
    with b, st.container(border=True):
        plot(charts.bar(top, "Word", "Count", "Most used words", height=300, horizontal=True))
    with c, st.container(border=True):
        plot(charts.bar(by_lang, "Language", "Translations", "By language", height=300, horizontal=True))

    st.markdown("### 🗂️ All translations")
    st.dataframe(df[["Time", "Language", "Text"]], hide_index=True, width="stretch")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("⬇️ Download CSV", df[["Time", "Language", "Text"]].to_csv(index=False).encode("utf-8"),
                       "signspeak_history.csv", "text/csv", width="stretch")
    if c2.button("🗑️ Clear history", width="stretch"):
        query("DELETE FROM history")
        st.rerun()


# =====================================================
# ABOUT
# =====================================================

else:
    page_header("ℹ️ About SignSpeak AI",
                "Recognises isolated Indian Sign Language signs and speaks them aloud.")

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("### 🔬 Pipeline")
        st.markdown("""
1. **OpenCV / WebRTC** captures webcam frames
2. **MediaPipe** finds 21 landmarks on each hand
3. Landmarks become **129 features** (position- and scale-independent)
4. A **Random Forest** classifies the sign
5. A **stability filter** accepts a sign held for several frames
6. **gTTS** speaks the translated sentence
""")
    with right, st.container(border=True):
        st.markdown("### 🧰 Technologies")
        st.markdown(" ".join(f'<span class="chip">{t}</span>' for t in
                             ["Python", "OpenCV", "MediaPipe", "NumPy", "scikit-learn", "Streamlit",
                              "WebRTC", "Plotly", "gTTS", "SQLite"]), unsafe_allow_html=True)
        st.markdown("### 🌐 Languages")
        st.markdown(" ".join(f'<span class="chip">{l}</span>' for l in LANGUAGES),
                    unsafe_allow_html=True)

    st.info("This is a prototype that recognises trained isolated signs. "
            "It is not a complete Indian Sign Language translator.")
