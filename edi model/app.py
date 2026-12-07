"""
SignSetu web app.
Run with the SignSetu environment:
  /Users/tejasjoshi/signsetu_metal_test/bin/python -m streamlit run app.py
Supports:
  1. ISL Sentence Translator (v3 CTC model: upload video or test held-out clips)
  2. Quick Signs & Live Camera (0-10 digit classifier from signsetu.py)
"""
import csv
import json
import os
import tempfile
import threading
import time

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

try:
    import av
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except ImportError:
    av = None
    VideoProcessorBase = object
    WebRtcMode = None
    webrtc_streamer = None
    WEBRTC_AVAILABLE = False

import signsetu as S
import signsetu_isl_inference as isl

_DIGIT_MODEL_LOCK = threading.Lock()

st.set_page_config(page_title="SignSetu", page_icon="🤟", layout="centered")
st.title("🤟 SignSetu")
st.caption("Sign language to text & speech — ISL sentence recognition (v3 CTC) and live quick signs.")


@st.cache_resource
def get_isl_bundle():
    return isl.load_isl_v3_bundle()


@st.cache_data
def get_isl_split_rows(split_name: str):
    path = os.path.join(isl.BASE, f"{split_name}.csv")
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


@st.cache_resource
def get_digit_model():
    return S.load_model()


@st.cache_resource
def get_speaker():
    return S.Speaker()


def render_speech_button(text: str, key_suffix: str):
    components.html(
        f"""
        <button id="b_{key_suffix}" style="padding:8px 14px;font-size:15px;cursor:pointer">🔊 Speak again</button>
        <script>
          const text = {json.dumps(text)};
          function speak() {{
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
          }}
          document.getElementById("b_{key_suffix}").onclick = speak;
          speak();
        </script>
        """,
        height=55,
    )


def render_isl_prediction(result: dict, speak_on: bool, speech_key: str):
    if result["gloss"]:
        st.success(f"**Predicted Gloss:** {result['gloss']}")
    else:
        st.warning(
            "Model predicted an empty gloss sequence. "
            "Ensure the signer's upper body and hands are clearly visible."
        )

    if result["match_type"] == "exact":
        st.info(f"**Matched English:** {result['english']}")
        if result["marathi"]:
            st.info(f"**Marathi:** {result['marathi']}")
    elif result["match_type"] == "hybrid":
        conf_pct = int(round(result.get("confidence", 0.0) * 100))
        st.info(f"**Matched English ({conf_pct}% confidence):** {result['english']}")
        if result["marathi"]:
            st.info(f"**Marathi:** {result['marathi']}")
        if result.get("raw_ctc_gloss") and result["raw_ctc_gloss"] != result["gloss"]:
            st.caption(f"Raw CTC beam gloss: `{result['raw_ctc_gloss']}`")
    elif result["match_type"] == "closest":
        overlap_pct = int(round(result.get("match_overlap", 0.0) * 100))
        st.info(f"**Closest English Match ({overlap_pct}% gloss overlap):** {result['english']}")
        if result["marathi"]:
            st.info(f"**Marathi:** {result['marathi']}")
    elif result["gloss"]:
        st.caption("No dataset sentence matched the predicted gloss closely enough for English/Marathi lookup.")

    st.caption(
        f"Frames: {result['frames']} | "
        f"Pose: {result['pose_rate']:.0%} | "
        f"Left hand: {result['left_hand_rate']:.0%} | "
        f"Right hand: {result['right_hand_rate']:.0%}"
    )

    if speak_on and result["english"]:
        render_speech_button(result["english"], speech_key)


app_mode = st.sidebar.radio(
    "Mode",
    ["ISL Sentence Translator (v3)", "Quick Signs & Live Camera (0-10)"],
)

if app_mode == "ISL Sentence Translator (v3)":
    try:
        with st.spinner("Loading ISL v3 CTC model..."):
            bundle = get_isl_bundle()
    except Exception as e:
        st.error(f"Could not load ISL v3 model: {e}")
        st.stop()

    st.caption(f"Loaded checkpoint: `{os.path.basename(bundle['checkpoint'])}`")
    mode = st.radio("Output", ["Text on screen", "Text + speech"], horizontal=True)
    speak_on = mode == "Text + speech"

    tab_dataset, tab_upload = st.tabs(["🧪 Test on ISL dataset clip", "📁 Upload ISL video"])

    with tab_dataset:
        split_choice = st.radio(
            "Dataset split",
            ["validation", "test", "train"],
            horizontal=True,
        )
        rows = get_isl_split_rows(split_choice)
        if not rows:
            st.warning(f"No rows found in {split_choice}.csv")
        else:
            idx = st.selectbox(
                "Choose an ISL clip",
                range(len(rows)),
                format_func=lambda i: f"{rows[i]['filename']} — {rows[i]['english']} ({rows[i]['video']})",
            )
            row = rows[idx]
            if st.button("Translate ISL Clip", type="primary", key="isl_dataset_btn"):
                seq_path = os.path.join(isl.BASE, "sequences", row["filename"])
                if not os.path.exists(seq_path):
                    st.error(f"Sequence file missing: {seq_path}")
                else:
                    seq = np.load(seq_path).astype(np.float32)
                    result = isl.predict_from_v3_sequence(bundle, seq)

                    st.subheader("Prediction")
                    render_isl_prediction(result, speak_on, "dataset")

                    st.divider()
                    st.markdown("**Ground-truth Reference**")
                    st.write(f"- **Reference Gloss:** `{row['gloss']}`")
                    st.write(f"- **Reference English:** {row['english']}")
                    st.write(f"- **Reference Marathi:** {row['marathi']}")

    with tab_upload:
        up = st.file_uploader(
            "Upload an Indian Sign Language video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="isl_upload",
        )
        if up:
            st.video(up)
            if st.button("Translate Uploaded Video", type="primary", key="isl_upload_btn"):
                suffix = os.path.splitext(up.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(up.getbuffer())
                    tmp_path = f.name
                try:
                    with st.spinner("Extracting MediaPipe Holistic landmarks and decoding..."):
                        result = isl.predict_from_video(bundle, tmp_path)
                except Exception as e:
                    st.error(f"Could not process video: {e}")
                    result = None
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                if result:
                    st.subheader("Prediction")
                    render_isl_prediction(result, speak_on, "upload")

else:
    try:
        model = get_digit_model()
    except (OSError, ValueError) as e:
        st.error(str(e))
        st.stop()
    speaker = get_speaker()

    st.caption(f"Trained signs in `signsetu_model.keras`: {', '.join(S.LABELS)}")
    mode = st.radio("Output", ["Text on screen", "Text + speech"], horizontal=True)
    speak_on = mode == "Text + speech"
    gap = st.slider(
        "Pause that ends a sentence (seconds)",
        1.0,
        5.0,
        S.SENT_GAP,
        0.5,
        help="After this long with no new sign, the words so far become one sentence.",
    )

    tab_video, tab_live = st.tabs(["📁 Upload video", "📷 Live camera"])

    with tab_video:
        up = st.file_uploader("Sign language video", type=["mp4", "mov", "avi", "mkv", "webm"])
        mirrored = st.checkbox("My video is already mirrored (selfie view)", value=False)
        if up:
            st.video(up)
            if st.button("Decode video", type="primary"):
                suffix = os.path.splitext(up.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(up.getbuffer())
                    path = f.name
                bar = st.progress(0.0, text="Reading signs...")
                try:
                    words, sentences = S.transcribe_video(
                        path,
                        model,
                        flip=not mirrored,
                        progress=lambda p: bar.progress(p),
                        end_gap=gap,
                    )
                except Exception as e:
                    st.error(f"Could not decode video: {e}")
                    words, sentences = [], []
                finally:
                    if os.path.exists(path):
                        os.remove(path)
                bar.empty()

                text = " ".join(sentences)
                if not words:
                    st.warning(
                        "No signs recognised. Make sure the signer's hands are clearly visible, "
                        "or try the mirrored option above."
                    )
                else:
                    st.subheader("English text")
                    st.success(text)
                    st.dataframe([{"time (s)": t, "sign": w} for t, w in words], hide_index=True)
                    if speak_on:
                        render_speech_button(text, "digit_upload")

    class LiveProcessor(VideoProcessorBase):
        def __init__(self):
            self.rec = S.Recognizer(model)
            self.builder = S.SentenceBuilder()
            self.h = None
            self.speak = False

        def recv(self, frame):
            img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
            if self.h is None:
                self.h = S.new_hands()
            res = self.h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                for hl in res.multi_hand_landmarks:
                    S.draw.draw_landmarks(img, hl, S.mp.solutions.hands.HAND_CONNECTIONS)
            now = time.time()
            with _DIGIT_MODEL_LOCK:
                word = self.rec.step(res, now)
            done = self.builder.update(word, now)
            if done and self.speak:
                speaker.say(done)
            cv2.putText(
                img,
                " ".join(self.builder.words)[-40:],
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
            )
            if self.builder.sentences:
                cv2.putText(
                    img,
                    self.builder.sentences[-1][-60:],
                    (20, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
            return av.VideoFrame.from_ndarray(img, format="bgr24")

    with tab_live:
        if not WEBRTC_AVAILABLE:
            st.warning(
                "Live camera requires `streamlit-webrtc` and `av` in your active Python environment."
            )
        else:
            st.caption("Click START and allow camera access. Sign one word at a time, then pause to finish the sentence.")
            ctx = webrtc_streamer(
                key="signsetu-live",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=LiveProcessor,
                media_stream_constraints={"video": True, "audio": False},
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                async_processing=True,
            )
            if st.button("Clear live text") and ctx.video_processor:
                ctx.video_processor.builder.sentences.clear()
                ctx.video_processor.builder.words.clear()
            st.caption("In live mode, speech plays from the computer running the app, one sentence at a time.")

            @st.fragment(run_every=0.4)
            def render_live_status():
                if not ctx.state.playing:
                    st.info("Click START above to begin live recognition.")
                    return
                p = ctx.video_processor
                if p:
                    p.speak = speak_on
                    p.builder.end_gap = gap
                    text = " ".join(p.builder.sentences)
                    if p.builder.words:
                        text += " " + " ".join(p.builder.words) + " ..."
                    if text.strip():
                        st.success(text.strip())
                    else:
                        st.info("Waiting for a sign...")

            render_live_status()
