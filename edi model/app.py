"""
SignSetu web app.
Run with:
  /Users/tejasjoshi/signsetu_metal_test/bin/python -m streamlit run app.py
Supports:
  1. ISL Sentence Translator: Live Webcam, Video Upload, and Dataset Explorer
  2. Quick Signs & Live Camera (0-10 digit classifier from signsetu.py)
"""
from collections import deque
import csv
import html
import json
import os
import tempfile
import threading
import time

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import cv2
import numpy as np
import pandas as pd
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
import signsetu_admin_utils as admin_utils
import signsetu_isl_inference as isl
import signsetu_ui as ui

_DIGIT_MODEL_LOCK = threading.Lock()

st.set_page_config(
    page_title="SignSetu — AI Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(ui.get_signsetu_css(), unsafe_allow_html=True)
ui.render_spotlight_tracker()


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


def render_speech_button(text: str, key_suffix: str, auto_play: bool = True):
    play_call = "speak();" if auto_play else ""
    components.html(
        f"""
        <button id="b_{key_suffix}" style="
            display:inline-flex;align-items:center;gap:8px;
            background:linear-gradient(135deg,#7c3aed 0%,#4c1d95 100%);
            color:#fef3c7;border:1px solid rgba(251,191,36,0.45);border-radius:10px;
            padding:8px 16px;font-family:'Space Grotesk',sans-serif;font-size:14px;font-weight:700;cursor:pointer;">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon><path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path><path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path></svg>
            <span>Speak Translation</span>
        </button>
        <script>
          const text = {json.dumps(text)};
          function speak() {{
            if (!('speechSynthesis' in window)) return;
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance(text);
            u.lang = "en-US";
            window.speechSynthesis.speak(u);
          }}
          document.getElementById("b_{key_suffix}").onclick = speak;
          {play_call}
        </script>
        """,
        height=48,
    )


def render_isl_prediction_card(result: dict, speak_on: bool, speech_key: str, auto_play: bool = True):
    english = html.escape(result.get("english") or "No sentence detected yet")
    marathi = html.escape(result.get("marathi") or "")
    gloss_tokens = result.get("tokens") or []
    match_type = result.get("match_type", "none")

    if match_type == "exact":
        badge_text = "Exact Gloss Match"
    elif match_type == "hybrid":
        conf_pct = int(round(result.get("confidence", 0.0) * 100))
        badge_text = f"Hybrid Match · {conf_pct}% confidence"
    elif match_type == "closest":
        overlap_pct = int(round(result.get("match_overlap", 0.0) * 100))
        badge_text = f"Closest Match · {overlap_pct}% overlap"
    else:
        badge_text = "Open CTC Decoding"

    pills_html = "".join(
        f'<span class="ss-gloss-pill">{html.escape(tok)}</span>' for tok in gloss_tokens
    ) or '<span class="ss-gloss-pill">&lt;EMPTY&gt;</span>'

    marathi_html = f'<div class="ss-marathi">{marathi}</div>' if marathi else ""

    raw_ctc = result.get("raw_ctc_gloss", "")
    raw_ctc_html = (
        f'<div style="font-size:0.78rem;color:#94a3b8;margin-top:0.25rem;">Raw CTC beam: <code>{html.escape(raw_ctc)}</code></div>'
        if raw_ctc and raw_ctc != result.get("gloss", "")
        else ""
    )

    top_cands = result.get("top_candidates") or []
    alt_pills = "".join(
        f'<span class="ss-gloss-pill" style="opacity:0.82;">{html.escape(c["english"])} ({c["confidence"]:.0%})</span>'
        for c in top_cands[1:3]
    )
    alt_html = (
        f'<div style="font-size:0.76rem;color:#94a3b8;margin-top:0.45rem;">Close alternatives: {alt_pills}</div>'
        if alt_pills and result.get("match_type") != "exact"
        else ""
    )

    card_html = f"""
    <div class="ss-card">
      <div class="ss-card-label">Translation · {html.escape(badge_text)}</div>
      <div class="ss-english">{english}</div>
      {marathi_html}
      <div class="ss-card-label" style="margin-top:0.4rem;">ISL Gloss Sequence</div>
      <div class="ss-gloss-row">{pills_html}</div>
      {raw_ctc_html}
      {alt_html}
      <div class="ss-meta-grid">
        <div class="ss-meta-box">
          <div class="ss-meta-val">{int(result.get('frames', 0))}</div>
          <div class="ss-meta-key">Frames</div>
        </div>
        <div class="ss-meta-box">
          <div class="ss-meta-val">{result.get('pose_rate', 0.0):.0%}</div>
          <div class="ss-meta-key">Pose</div>
        </div>
        <div class="ss-meta-box">
          <div class="ss-meta-val">{result.get('left_hand_rate', 0.0):.0%}</div>
          <div class="ss-meta-key">Left Hand</div>
        </div>
        <div class="ss-meta-box">
          <div class="ss-meta-val">{result.get('right_hand_rate', 0.0):.0%}</div>
          <div class="ss-meta-key">Right Hand</div>
        </div>
      </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    if not result.get("gloss"):
        st.warning("Ensure your upper body and hands are clearly visible in the frame.")
    elif result.get("low_confidence"):
        st.warning(
            "Low confidence match — sit slightly back so head, chest, and both hands are clearly framed, then pause ~1s after signing. "
            "For rare phrases (e.g. 'hello you how'), record 2–3 clips in Admin Studio -> Add Training Data and run a quick warm-start fine-tune."
        )

    if speak_on and result.get("english"):
        render_speech_button(result["english"], speech_key, auto_play=auto_play)


def _draw_holistic_overlay(bgr_img, result):
    mp_draw = isl.mp.solutions.drawing_utils
    mp_hol = isl.mp.solutions.holistic
    if result.pose_landmarks:
        mp_draw.draw_landmarks(
            bgr_img,
            result.pose_landmarks,
            mp_hol.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_draw.DrawingSpec(color=(56, 189, 248), thickness=1, circle_radius=2),
            connection_drawing_spec=mp_draw.DrawingSpec(color=(14, 165, 233), thickness=2),
        )
    if result.left_hand_landmarks:
        mp_draw.draw_landmarks(
            bgr_img,
            result.left_hand_landmarks,
            mp_hol.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_draw.DrawingSpec(color=(52, 211, 153), thickness=2, circle_radius=3),
            connection_drawing_spec=mp_draw.DrawingSpec(color=(16, 185, 129), thickness=2),
        )
    if result.right_hand_landmarks:
        mp_draw.draw_landmarks(
            bgr_img,
            result.right_hand_landmarks,
            mp_hol.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_draw.DrawingSpec(color=(251, 191, 36), thickness=2, circle_radius=3),
            connection_drawing_spec=mp_draw.DrawingSpec(color=(245, 158, 11), thickness=2),
        )


with st.sidebar:
    st.markdown("### 🤟 SignSetu Navigation")
    portal_options = ["User Translator"]
    if os.environ.get("SIGNSETU_PORTAL", "").strip().lower() != "user":
        portal_options.append("Admin Studio")
    portal_mode = st.radio(
        "Interface Mode",
        portal_options,
        index=0,
        help="User Translator is open to all users. Admin Studio requires administrator login.",
    )
    st.divider()

if portal_mode == "User Translator":
    with st.sidebar:
        st.markdown("#### Translator Controls")
        app_mode = st.radio(
            "Workspace",
            ["ISL Sentence Translator", "Quick Signs (0–10)"],
            index=0,
        )
        output_mode = st.radio("Output Mode", ["Text on screen", "Text + speech"], horizontal=False)
        speak_on = output_mode == "Text + speech"
        st.divider()
else:
    app_mode = "Admin Studio"
    output_mode = "Text on screen"
    speak_on = False

ui.render_dark_veil(
    color="#8b5cf6" if portal_mode == "Admin Studio" else "#6b12ff",
    speed=0.50,
    scale=1.08,
    flow=1.05,
    warp=0.10,
    variation=3 if portal_mode == "Admin Studio" else 2,
    brightness=0.86,
    sheen=0.38,
    glow=0.48,
    grain=0.03,
    quality=0.5,
    mouse_interaction=True,
    mouse_strength=1.0,
    intro=True,
    opacity=0.90,
)


def _sync_left_menu(settings_config: dict | None = None) -> None:
    """Sync unified left StaggeredMenu with active portal, workspace, and settings."""
    ui.render_staggered_menu(
        active_portal=portal_mode,
        active_workspace=app_mode,
        admin_enabled=os.environ.get("SIGNSETU_PORTAL", "").strip().lower() != "user",
        accent_color="#fbbf24" if portal_mode == "Admin Studio" else "#f59e0b",
        settings_config=settings_config,
    )


if portal_mode == "Admin Studio":
    if not st.session_state.get("admin_authenticated", False):
        _sync_left_menu(None)
        st.markdown(
            """
            <div class="ss-hero ss-hero-locked">
              <div class="ss-hero-eyebrow">RESTRICTED WORKSPACE · PBKDF2 GUARD</div>
              <div class="ss-hero-title">
                <span class="ss-hero-icon ss-svg-icon">
                  <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#fde68a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"></rect><path d="M7 11V7a5 5 0 0 1 10 0v4"></path></svg>
                </span>
                <span>Admin Studio Locked</span>
              </div>
              <div class="ss-hero-sub">Restricted area — dataset management and model retraining require administrator credentials.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not admin_utils.is_admin_configured():
            st.error(
                "Admin credentials are not configured on this machine. "
                "Set `SIGNSETU_ADMIN_PIN` or initialize local credentials via `signsetu_admin_utils.set_admin_credentials`."
            )
            st.stop()

        _, col_login, _ = st.columns([0.8, 1.2, 0.8])
        with col_login:
            with st.form("admin_login_form", clear_on_submit=False):
                st.markdown("#### Administrator Sign In")
                in_user = st.text_input("Username", placeholder="Enter admin username")
                in_pass = st.text_input("Password", type="password", placeholder="Enter admin password")
                submitted = st.form_submit_button("Unlock Admin Studio", type="primary", use_container_width=True)
            if submitted:
                if admin_utils.verify_admin_credentials(in_user, in_pass):
                    st.session_state["admin_authenticated"] = True
                    st.session_state["admin_user"] = in_user.strip()
                    st.rerun()
                else:
                    st.error("Invalid admin username or password. Access denied.")
        st.stop()

    try:
        with st.spinner("Loading ISL model bundle for Admin Studio..."):
            bundle = get_isl_bundle()
    except Exception as e:
        st.error(f"Could not load ISL model: {e}")
        st.stop()

    meta_df, splits, vocab_map = admin_utils.load_corpus_tables(isl.BASE)
    ckpt_info = admin_utils.get_checkpoint_info()
    train_status = admin_utils.read_training_status()

    with st.sidebar:
        st.success(f"Signed in as `{st.session_state.get('admin_user', 'admin')}`")
        if st.button("Lock / Log Out Admin", use_container_width=True):
            st.session_state["admin_authenticated"] = False
            st.session_state.pop("admin_user", None)
            st.rerun()
        st.divider()
        st.markdown("#### Admin Settings")
        admin_scope = st.radio(
            "Evaluator Vocabulary Scope",
            [
                "All Classes & Sentences",
                "61 Everyday Signs & Phrases",
                "177 Sentences Only (ISLVT + CSLRT)",
            ],
            index=0,
        )
        if admin_scope.startswith("61 "):
            eval_sources = ("vid61",)
        elif admin_scope.startswith("177 "):
            eval_sources = ("islvt", "cslrt")
        else:
            eval_sources = None
        if st.button("Reload Model & Cache", use_container_width=True):
            get_isl_bundle.clear()
            get_isl_split_rows.clear()
            st.rerun()

    _sync_left_menu(
        {
            "title": "Admin Controls",
            "subtitle": f"Signed in as {st.session_state.get('admin_user', 'admin')} · {os.path.basename(ckpt_info['path'])} ({ckpt_info['size_mb']} MB)",
            "groups": [
                {
                    "label": "Evaluator Vocabulary Scope",
                    "options": [
                        {
                            "display": "All 238 Classes",
                            "match": "All Classes & Sentences",
                            "active": admin_scope == "All Classes & Sentences",
                        },
                        {
                            "display": "61 Everyday Signs",
                            "match": "61 Everyday Signs & Phrases",
                            "active": admin_scope.startswith("61 "),
                        },
                        {
                            "display": "177 Sentences",
                            "match": "177 Sentences Only (ISLVT + CSLRT)",
                            "active": admin_scope.startswith("177 "),
                        },
                    ],
                }
            ],
            "actions": [
                {"label": "Reload Cache", "match": "Reload Model & Cache"},
                {"label": "Lock Admin", "match": "Lock / Log Out Admin"},
            ],
        }
    )

    st.markdown(
        f"""
        <div class="ss-hero ss-hero-admin">
          <div class="ss-hero-eyebrow">ADMINISTRATOR CONSOLE · CORPUS &amp; TRAINING</div>
          <div class="ss-hero-title"><span class="ss-hero-icon">🤟</span><span>SignSetu · Admin Studio</span></div>
          <div class="ss-hero-sub">Dataset inspection, custom video ingestion, model training &amp; held-out clip evaluation</div>
          <div class="ss-badges">
            <span class="ss-badge ss-badge-green">{len(meta_df)} Total Clips</span>
            <span class="ss-badge">{len(splits['train'])} Train / {len(splits['validation'])} Val / {len(splits['test'])} Test</span>
            <span class="ss-badge">{int(meta_df['gloss'].nunique()) if not meta_df.empty else 0} Classes &amp; Sentences</span>
            <span class="ss-badge">{len(vocab_map)} Gloss Tokens</span>
          </div>
          <div class="ss-marquee-wrap"><div class="ss-marquee-track">
            <span>CORPUS MANAGEMENT</span><span class="ss-dot"></span>
            <span>1,633-D HOLISTIC EXTRACTION</span><span class="ss-dot"></span>
            <span>BI-LSTM + CTC BEAM TRAINING</span><span class="ss-dot"></span>
            <span>HELD-OUT CHECKPOINT EVALUATION</span><span class="ss-dot"></span>
            <span>CORPUS MANAGEMENT</span><span class="ss-dot"></span>
            <span>1,633-D HOLISTIC EXTRACTION</span><span class="ss-dot"></span>
            <span>BI-LSTM + CTC BEAM TRAINING</span><span class="ss-dot"></span>
            <span>HELD-OUT CHECKPOINT EVALUATION</span>
          </div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_ds_stats, tab_add_data, tab_train, tab_ds_eval = st.tabs(
        ["Dataset Overview", "Add Training Data", "Model Training", "Dataset Explorer"]
    )

    with tab_ds_stats:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Clips", len(meta_df))
        k2.metric("Train / Val / Test", f"{len(splits['train'])} / {len(splits['validation'])} / {len(splits['test'])}")
        k3.metric("Unique Signs & Sentences", int(meta_df["gloss"].nunique()) if not meta_df.empty else 0)
        k4.metric("CTC Vocabulary Tokens", len(vocab_map))

        st.markdown("#### Corpus Source Breakdown")
        src_rows = admin_utils.compute_source_summary(meta_df, splits)
        if src_rows:
            st.dataframe(src_rows, use_container_width=True, hide_index=True)

        st.markdown("#### Class & Sentence Catalog")
        class_df = admin_utils.compute_class_summary(meta_df, splits)
        if not class_df.empty:
            fc1, fc2 = st.columns([2.0, 1.0])
            with fc1:
                search_q = st.text_input("Search gloss, English, or Marathi", placeholder="e.g. hello, fever, thank you")
            with fc2:
                src_filter = st.selectbox("Filter by source", ["All"] + sorted(meta_df["source"].astype(str).unique().tolist()))

            view_df = class_df.copy()
            if search_q.strip():
                q_low = search_q.strip().lower()
                mask = (
                    view_df["Gloss"].str.lower().str.contains(q_low, na=False)
                    | view_df["English"].str.lower().str.contains(q_low, na=False)
                    | view_df["Marathi"].str.lower().str.contains(q_low, na=False)
                )
                view_df = view_df[mask]
            if src_filter != "All":
                view_df = view_df[view_df["Sources"].str.contains(src_filter, na=False)]

            st.caption(f"Showing {len(view_df)} of {len(class_df)} classes/sentences")
            st.dataframe(view_df, use_container_width=True, hide_index=True)

        meta_csv_path = os.path.join(isl.BASE, "metadata.csv")
        if os.path.exists(meta_csv_path):
            with open(meta_csv_path, "rb") as mf:
                st.download_button(
                    "Download metadata.csv",
                    data=mf.read(),
                    file_name="metadata.csv",
                    mime="text/csv",
                )

        with st.expander("Security · Change Admin Password", expanded=False):
            with st.form("change_admin_pw_form", clear_on_submit=True):
                new_u = st.text_input("New Username", value=st.session_state.get("admin_user", "admin"))
                new_p = st.text_input("New Password (min 6 chars)", type="password")
                if st.form_submit_button("Save Credentials", use_container_width=True):
                    try:
                        admin_utils.set_admin_credentials(new_u, new_p)
                        st.session_state["admin_user"] = new_u.strip()
                        st.success("Admin credentials updated.")
                    except Exception as exc:
                        st.error(str(exc))

    with tab_add_data:
        class AdminClipRecorder(VideoProcessorBase):
            def __init__(self):
                self.holistic = None
                self.lock = threading.Lock()
                self.recording = False
                self.frames = []
                self.timestamps = []
                self.mirror_preview = True
                self.flip_camera_input = False

            def start_recording(self):
                with self.lock:
                    self.frames = []
                    self.timestamps = []
                    self.recording = True

            def stop_recording(self):
                with self.lock:
                    self.recording = False

            def clear_recording(self):
                with self.lock:
                    self.recording = False
                    self.frames = []
                    self.timestamps = []

            def snapshot(self):
                with self.lock:
                    return list(self.frames), list(self.timestamps), bool(self.recording)

            def recv(self, frame):
                bgr = frame.to_ndarray(format="bgr24")
                if self.flip_camera_input:
                    bgr = cv2.flip(bgr, 1)
                h0, w0 = bgr.shape[:2]
                if w0 > 640:
                    new_h = max(1, int(round(h0 * (640.0 / w0))))
                    bgr = cv2.resize(bgr, (640, new_h), interpolation=cv2.INTER_AREA)
                if self.holistic is None:
                    self.holistic = isl.mp.solutions.holistic.Holistic(
                        static_image_mode=False,
                        model_complexity=1,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                now = time.monotonic()
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                feat, result = isl.extract_holistic_frame(rgb, self.holistic)
                _draw_holistic_overlay(bgr, result)

                with self.lock:
                    if self.recording and len(self.frames) < 240:
                        self.frames.append(feat)
                        self.timestamps.append(now)
                    rec_now = self.recording
                    cnt = len(self.frames)
                    dur = (self.timestamps[-1] - self.timestamps[0]) if len(self.timestamps) >= 2 else 0.0

                disp = cv2.flip(bgr, 1) if self.mirror_preview else bgr
                h, w = disp.shape[:2]
                overlay = disp.copy()
                cv2.rectangle(overlay, (0, 0), (w, 42), (15, 23, 42), -1)
                cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)
                if rec_now:
                    hud = f"REC {dur:.1f}s ({cnt} frames)"
                    color = (248, 113, 113)
                elif cnt > 0:
                    hud = f"CAPTURED {dur:.1f}s ({cnt} frames)"
                    color = (110, 231, 183)
                else:
                    hud = "RECORDER READY"
                    color = (203, 213, 225)
                cv2.putText(disp, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
                return av.VideoFrame.from_ndarray(disp, format="bgr24")

        col_add_l, col_add_r = st.columns([1.15, 0.95], gap="large")
        with col_add_l:
            st.markdown("#### Add Labeled ISL Clip")
            existing_glosses = sorted(meta_df["gloss"].dropna().astype(str).unique().tolist()) if not meta_df.empty else []
            label_mode = st.radio(
                "Target Sign / Sentence",
                ["Add clip to existing class", "Create a new sign / sentence"],
                horizontal=True,
            )

            if label_mode == "Add clip to existing class" and existing_glosses:
                sel_gloss = st.selectbox("Select Existing Gloss", existing_glosses)
                info = bundle["lookup"].get(sel_gloss, {})
                in_gloss = sel_gloss
                in_eng = st.text_input("English Translation", value=info.get("english", sel_gloss))
                in_mar = st.text_input("Marathi Translation (optional)", value=info.get("marathi", ""))
            else:
                in_gloss = st.text_input("Gloss Words (lowercase space-separated)", placeholder="e.g. help me please")
                in_eng = st.text_input("English Translation", placeholder="e.g. please help me")
                in_mar = st.text_input("Marathi Translation (optional)", placeholder="e.g. कृपया मला मदत करा")

            target_split = st.radio("Assign to Split", ["train", "validation", "test"], horizontal=True, index=0)
            capture_src = st.radio(
                "Input Source",
                ["Record Live Webcam Clip", "Upload Video File"],
                horizontal=True,
            )

            if capture_src == "Upload Video File":
                new_vid = st.file_uploader(
                    "Upload Training Video",
                    type=["mp4", "mov", "avi", "mkv", "webm"],
                    key="admin_add_vid",
                )
                add_btn = st.button(
                    "Extract Landmarks & Add Clip",
                    type="primary",
                    use_container_width=True,
                    disabled=(new_vid is None or not in_gloss.strip()),
                )
                if add_btn and new_vid is not None:
                    suffix = os.path.splitext(new_vid.name)[1] or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf_vid:
                        tf_vid.write(new_vid.getbuffer())
                        tmp_vid_path = tf_vid.name
                    try:
                        with st.spinner("Extracting 1,633-D MediaPipe Holistic landmarks and updating dataset..."):
                            added = admin_utils.add_labeled_video_sample(
                                video_path=tmp_vid_path,
                                original_name=new_vid.name,
                                gloss_text=in_gloss,
                                english_text=in_eng,
                                marathi_text=in_mar,
                                split_name=target_split,
                                base_dir=isl.BASE,
                            )
                        get_isl_split_rows.clear()
                        st.success(
                            f"Added `{added['filename']}` to `{target_split}` "
                            f"({added['frames']} frames · L:{added['left_hand_detection']:.0%} R:{added['right_hand_detection']:.0%}). "
                            f"Fine-tune in the **Model Training** tab to learn this sample."
                        )
                    except Exception as exc:
                        st.error(f"Could not add video clip: {exc}")
                    finally:
                        if os.path.exists(tmp_vid_path):
                            os.remove(tmp_vid_path)
            else:
                if not WEBRTC_AVAILABLE:
                    st.warning("Live webcam recording requires `streamlit-webrtc` and `av` in your Python environment.")
                else:
                    rec_c1, rec_c2 = st.columns(2)
                    with rec_c1:
                        rec_mirror = st.toggle("Mirror recorder preview", value=True, key="admin_rec_mirror")
                    with rec_c2:
                        rec_flip = st.toggle("Camera feed already mirrored", value=False, key="admin_rec_flip")

                    rec_ctx = webrtc_streamer(
                        key="admin-clip-recorder",
                        mode=WebRtcMode.SENDRECV,
                        video_processor_factory=AdminClipRecorder,
                        media_stream_constraints={
                            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 24}},
                            "audio": False,
                        },
                        async_processing=True,
                    )
                    if rec_ctx.video_processor:
                        rec_ctx.video_processor.mirror_preview = rec_mirror
                        rec_ctx.video_processor.flip_camera_input = rec_flip

                    r_b1, r_b2, r_b3 = st.columns(3)
                    with r_b1:
                        if st.button("Start Recording", use_container_width=True, disabled=not rec_ctx.state.playing):
                            if rec_ctx.video_processor:
                                rec_ctx.video_processor.start_recording()
                    with r_b2:
                        if st.button("Stop Recording", use_container_width=True, disabled=not rec_ctx.state.playing):
                            if rec_ctx.video_processor:
                                rec_ctx.video_processor.stop_recording()
                    with r_b3:
                        if st.button("Clear Clip", use_container_width=True, disabled=not rec_ctx.state.playing):
                            if rec_ctx.video_processor:
                                rec_ctx.video_processor.clear_recording()

                    @st.fragment(run_every=0.8 if (rec_ctx and rec_ctx.state.playing) else None)
                    def _render_recorder_status():
                        if rec_ctx and rec_ctx.video_processor:
                            fr, ts, is_rec = rec_ctx.video_processor.snapshot()
                            if is_rec:
                                dur = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
                                st.info(f"Recording live... {len(fr)} frames ({dur:.1f}s)")
                            elif fr:
                                dur = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
                                seq_tmp = np.stack(fr).astype(np.float32)
                                l_rate = float(seq_tmp[:, 1631].mean())
                                r_rate = float(seq_tmp[:, 1632].mean())
                                st.success(
                                    f"Captured {len(fr)} frames ({dur:.1f}s) · Left hand: {l_rate:.0%} · Right hand: {r_rate:.0%}"
                                )
                            else:
                                st.caption("Click **START** above, then **Start Recording**, perform the sign clearly, and click **Stop Recording**.")

                    _render_recorder_status()

                    if st.button(
                        "Save Recorded Clip to Dataset",
                        type="primary",
                        use_container_width=True,
                        disabled=not in_gloss.strip(),
                    ):
                        if not (rec_ctx and rec_ctx.video_processor):
                            st.error("Start the webcam recorder first and record a sign clip.")
                        else:
                            rec_ctx.video_processor.stop_recording()
                            fr, ts, _ = rec_ctx.video_processor.snapshot()
                            if len(fr) < 8:
                                st.error(f"Recorded clip is too short ({len(fr)} frames). Record at least 1 second of signing.")
                            else:
                                try:
                                    seq_raw = np.stack(fr).astype(np.float32)
                                    added = admin_utils.add_labeled_raw_sequence(
                                        seq=seq_raw,
                                        timestamps=ts,
                                        source_label=f"rec_{time.strftime('%Y%m%d_%H%M%S')}.npy",
                                        gloss_text=in_gloss,
                                        english_text=in_eng,
                                        marathi_text=in_mar,
                                        split_name=target_split,
                                        base_dir=isl.BASE,
                                    )
                                    rec_ctx.video_processor.clear_recording()
                                    get_isl_split_rows.clear()
                                    st.success(
                                        f"Saved `{added['filename']}` to `{target_split}` "
                                        f"({added['frames']} resampled frames · L:{added['left_hand_detection']:.0%} R:{added['right_hand_detection']:.0%}). "
                                        f"Go to **Model Training** to run a warm-start fine-tune."
                                    )
                                except Exception as exc:
                                    st.error(f"Could not save recorded clip: {exc}")

        with col_add_r:
            st.markdown("#### Custom Uploaded Clips")
            custom_df = meta_df[meta_df["source"] == "custom"] if not meta_df.empty else pd.DataFrame()
            if custom_df.empty:
                st.info("No custom clips added via Admin Studio yet. Upload a clip on the left to expand your dataset.")
            else:
                st.dataframe(
                    custom_df[["filename", "gloss", "english", "frames", "left_hand_detection", "right_hand_detection"]],
                    use_container_width=True,
                    hide_index=True,
                )
                del_target = st.selectbox("Select custom clip to remove", custom_df["filename"].tolist())
                if st.button("Remove Selected Custom Clip", use_container_width=True):
                    if admin_utils.delete_custom_sample(del_target, isl.BASE):
                        get_isl_split_rows.clear()
                        st.success(f"Removed `{del_target}`.")
                        st.rerun()

    with tab_train:
        col_tr_l, col_tr_r = st.columns([0.95, 1.25], gap="large")
        with col_tr_l:
            st.markdown("#### Training Configuration")
            tr_resume = st.toggle(
                "Warm-start from best checkpoint (fast fine-tune)",
                value=ckpt_info["exists"],
                help="Resumes from existing weights and preserves the best checkpoint unless validation accuracy improves.",
            )
            tr_epochs = st.slider("Epochs", 5, 100, 15 if tr_resume else 70, 5)
            tr_batch = st.selectbox("Batch Size", [8, 16, 32], index=1)
            tr_lr = st.number_input(
                "Peak Learning Rate",
                min_value=0.0002,
                max_value=0.01,
                value=0.0008 if tr_resume else 0.0025,
                step=0.0002,
                format="%.4f",
            )
            tr_patience = st.slider("Early Stopping Patience", 6, 35, 10 if tr_resume else 22, 2)

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if st.button(
                    "Start Training",
                    type="primary",
                    use_container_width=True,
                    disabled=train_status["running"],
                ):
                    try:
                        pid = admin_utils.start_training_job(
                            epochs=tr_epochs,
                            batch_size=tr_batch,
                            lr=tr_lr,
                            patience=tr_patience,
                            dataset_dir=isl.BASE,
                            resume_from_best=tr_resume,
                        )
                        st.success(f"Training started in background (PID {pid}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not start training: {exc}")
            with b_col2:
                if st.button(
                    "Stop Training",
                    use_container_width=True,
                    disabled=not train_status["running"],
                ):
                    admin_utils.stop_training_job()
                    st.warning("Stopped active training process.")
                    st.rerun()

            if st.button("Reload Latest Checkpoint into App", use_container_width=True):
                get_isl_bundle.clear()
                st.success("Cleared cached weights; translator will use the latest checkpoint.")

            st.caption(
                f"Active checkpoint: `{ckpt_info['path']}`  \n"
                f"Size: `{ckpt_info['size_mb']} MB` · Saved: `{ckpt_info['updated']}`"
            )

        with col_tr_r:
            st.markdown("#### Live Training Monitor")

            @st.fragment(run_every=3.0 if train_status["running"] else None)
            def render_train_monitor():
                st_now = admin_utils.read_training_status()
                if st_now["running"]:
                    st.markdown(
                        f'<span class="ss-status-pill ss-status-busy">Training Running (PID {st_now["pid"]})</span>',
                        unsafe_allow_html=True,
                    )
                    if st_now["max_epochs"] > 0:
                        st.progress(min(1.0, st_now["latest_epoch"] / st_now["max_epochs"]), text=f"Epoch {st_now['latest_epoch']} / {st_now['max_epochs']}")
                else:
                    st.markdown(
                        '<span class="ss-status-pill ss-status-idle">Trainer Idle</span>',
                        unsafe_allow_html=True,
                    )

                if st_now["epochs"]:
                    ep_df = pd.DataFrame(st_now["epochs"])
                    st.line_chart(ep_df.set_index("Epoch")[["Hybrid Acc (%)", "Val WER (%)"]])
                    st.dataframe(ep_df.tail(10), use_container_width=True, hide_index=True)

                if st_now["tail"]:
                    st.code(st_now["tail"], language="text")
                else:
                    st.info("No Admin training log yet. Click **Start Training** to train on the active dataset.")

            render_train_monitor()

    with tab_ds_eval:
        col_ds_l, col_ds_r = st.columns([1.0, 1.05], gap="large")
        with col_ds_l:
            split_choice = st.radio(
                "Dataset split",
                ["validation", "test", "train"],
                horizontal=True,
            )
            rows = get_isl_split_rows(split_choice)
            src_opts = ["all"] + sorted({r.get("source", "islvt") for r in rows})
            eval_src_filter = st.selectbox("Filter clips by source", src_opts)
            if eval_src_filter != "all":
                rows = [r for r in rows if r.get("source", "islvt") == eval_src_filter]

            if not rows:
                st.warning(f"No matching rows found in {split_choice}.csv")
                row = None
                run_ds = False
            else:
                idx = st.selectbox(
                    "Choose an ISL clip",
                    range(len(rows)),
                    format_func=lambda i: f"{rows[i]['filename']} — {rows[i]['english']} ({rows[i]['video']})",
                )
                row = rows[idx]
                st.caption(f"Source: `{row.get('source', 'islvt')}` · Video: `{row['video']}` · Frames: `{row['frames']}`")
                run_ds = st.button("Translate ISL Clip", type="primary", use_container_width=True, key="isl_dataset_btn")

        with col_ds_r:
            if row and run_ds:
                seq_path = os.path.join(isl.BASE, "sequences", row["filename"])
                if not os.path.exists(seq_path):
                    st.error(f"Sequence file missing: {seq_path}")
                else:
                    seq = np.load(seq_path).astype(np.float32)
                    st.session_state["isl_ds_result"] = isl.predict_from_v3_sequence(
                        bundle, seq, allowed_sources=eval_sources
                    )
                    st.session_state["isl_ds_ref"] = row

            if st.session_state.get("isl_ds_result"):
                render_isl_prediction_card(st.session_state["isl_ds_result"], False, "dataset")
                ref = st.session_state.get("isl_ds_ref", {})
                if ref:
                    mar_ref = f" · Marathi: {html.escape(ref['marathi'])}" if ref.get("marathi") else ""
                    st.markdown(
                        f"""
                        <div class="ss-history-item" style="border-left-color:#38bdf8;">
                          <div class="ss-card-label">Ground-Truth Reference</div>
                          <div><b>English:</b> {html.escape(str(ref.get('english', '')))}{mar_ref}</div>
                          <div style="font-size:0.82rem;color:#94a3b8;"><b>Gloss:</b> <code>{html.escape(str(ref.get('gloss', '')))}</code></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    """
                    <div class="ss-card">
                      <div class="ss-card-label">Dataset Explorer</div>
                      <div class="ss-english" style="font-size:1.15rem;color:#94a3b8;">
                        Pick any clip on the left and click Translate ISL Clip to compare prediction vs reference.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

elif app_mode == "ISL Sentence Translator":
    try:
        with st.spinner("Loading ISL Multi-Task CTC model..."):
            bundle = get_isl_bundle()
    except Exception as e:
        st.error(f"Could not load ISL model: {e}")
        st.stop()

    speaker = get_speaker()
    num_sentences = len(bundle["sentence_list"])
    num_vocab = len(bundle["word_to_id"])

    with st.sidebar:
        st.markdown("#### Recognition Scope")
        scope_choice = st.radio(
            "Vocabulary Mode",
            [
                "All 238 Signs & Sentences",
                "61 Everyday Signs & Phrases (99.2% Acc)",
                "177 Sentences Only (ISLVT + CSLRT)",
            ],
            index=0,
            help="Use '61 Everyday Signs & Phrases' for highest live accuracy on greetings & common words, or 'All 238' for full sentence support.",
        )
        if scope_choice.startswith("61 "):
            allowed_sources = ("vid61",)
        elif scope_choice.startswith("177 "):
            allowed_sources = ("islvt", "cslrt")
        else:
            allowed_sources = None

        st.markdown("#### Live Camera Settings")
        auto_translate = st.toggle("Auto-translate on pause", value=True)
        mirror_preview = st.toggle("Mirror selfie preview", value=True)
        flip_camera_input = st.toggle(
            "Camera feed already mirrored",
            value=False,
            help="Enable only if MediaPipe swaps your Left/Right hands on screen.",
        )
        st.session_state.setdefault("_ss_pause_frames", 18)
        st.session_state.setdefault("_ss_min_sign_frames", 16)

        def _adj_int(state_key: str, delta: int, lo: int, hi: int) -> None:
            st.session_state[state_key] = max(lo, min(hi, int(st.session_state[state_key]) + delta))

        st.button("__ss_dec_pause", on_click=_adj_int, args=("_ss_pause_frames", -2, 8, 36))
        st.button("__ss_inc_pause", on_click=_adj_int, args=("_ss_pause_frames", 2, 8, 36))
        st.button("__ss_dec_minframes", on_click=_adj_int, args=("_ss_min_sign_frames", -2, 10, 40))
        st.button("__ss_inc_minframes", on_click=_adj_int, args=("_ss_min_sign_frames", 2, 10, 40))
        pause_frames = st.session_state["_ss_pause_frames"]
        min_sign_frames = st.session_state["_ss_min_sign_frames"]
        st.divider()
        st.caption(f"Dataset: `{bundle['base_dir']}`")
        st.caption(f"Checkpoint: `{os.path.basename(bundle['checkpoint'])}`")

    _sync_left_menu(
        {
            "title": "Translator & Camera Settings",
            "subtitle": f"Checkpoint: {os.path.basename(bundle['checkpoint'])}",
            "groups": [
                {
                    "label": "Output Mode",
                    "options": [
                        {"display": "Text on screen", "match": "Text on screen", "active": output_mode == "Text on screen"},
                        {"display": "Text + speech", "match": "Text + speech", "active": output_mode == "Text + speech"},
                    ],
                },
                {
                    "label": "Recognition Scope",
                    "options": [
                        {"display": "All 238 Signs", "match": "All 238 Signs & Sentences", "active": scope_choice.startswith("All ")},
                        {"display": "61 Everyday (99.2%)", "match": "61 Everyday Signs & Phrases", "active": scope_choice.startswith("61 ")},
                        {"display": "177 Sentences", "match": "177 Sentences Only (ISLVT + CSLRT)", "active": scope_choice.startswith("177 ")},
                    ],
                },
            ],
            "toggles": [
                {"label": "Auto-translate on pause", "match": "Auto-translate on pause", "value": bool(auto_translate)},
                {"label": "Mirror selfie preview", "match": "Mirror selfie preview", "value": bool(mirror_preview)},
                {"label": "Camera feed mirrored", "match": "Camera feed already mirrored", "value": bool(flip_camera_input)},
            ],
            "sliders": [
                {
                    "label": "Pause threshold (frames)",
                    "decMatch": "__ss_dec_pause",
                    "incMatch": "__ss_inc_pause",
                    "value": int(pause_frames),
                },
                {
                    "label": "Min active hand frames",
                    "decMatch": "__ss_dec_minframes",
                    "incMatch": "__ss_inc_minframes",
                    "value": int(min_sign_frames),
                },
            ],
        }
    )

    st.markdown(
        f"""
        <div class="ss-hero">
          <div class="ss-hero-eyebrow">INDIAN SIGN LANGUAGE · REAL-TIME TRANSLATION</div>
          <div class="ss-hero-title"><span class="ss-hero-icon">🤟</span><span>SignSetu</span></div>
          <div class="ss-hero-sub">Real-time Indian Sign Language to English &amp; Marathi translation</div>
          <div class="ss-badges">
            <span class="ss-badge ss-badge-green">{num_sentences} ISL Classes &amp; Sentences</span>
            <span class="ss-badge">{num_vocab} Gloss Tokens</span>
            <span class="ss-badge">272-Dim View-Invariant Features</span>
            <span class="ss-badge">ISLVT + CSLRT + 61-Class ISL</span>
          </div>
          <div class="ss-marquee-wrap"><div class="ss-marquee-track">
            <span>REAL-TIME WEBRTC HOLISTIC TRACKING</span><span class="ss-dot"></span>
            <span>272-DIM VIEW-INVARIANT POSE + HANDS</span><span class="ss-dot"></span>
            <span>CTC BEAM SEARCH + BILINGUAL PHRASE DECODING</span><span class="ss-dot"></span>
            <span>ENGLISH &amp; MARATHI VOICE SYNTHESIS</span><span class="ss-dot"></span>
            <span>REAL-TIME WEBRTC HOLISTIC TRACKING</span><span class="ss-dot"></span>
            <span>272-DIM VIEW-INVARIANT POSE + HANDS</span><span class="ss-dot"></span>
            <span>CTC BEAM SEARCH + BILINGUAL PHRASE DECODING</span><span class="ss-dot"></span>
            <span>ENGLISH &amp; MARATHI VOICE SYNTHESIS</span>
          </div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_upload = st.tabs(
        ["Live ISL Translation", "Upload ISL Video"]
    )

    class ISLLiveProcessor(VideoProcessorBase):
        def __init__(self):
            self.holistic = None
            self.lock = threading.Lock()
            self.pre_roll = deque(maxlen=10)
            self.frames = []
            self.timestamps = []
            self.hand_flags = []
            self.signing_active = False
            self.idle_frames = 0
            self.still_frames = 0
            self.idle_since = None
            self.still_since = None
            self.wrist_hist = deque(maxlen=5)
            self.recent_ts = deque(maxlen=25)
            self.auto_translate = True
            self.mirror_preview = True
            self.flip_camera_input = False
            self.pause_frames = 18
            self.min_frames = 16
            self.allowed_sources = None
            self.speak = False
            self.is_inferring = False
            self.status = "READY"
            self.latest_result = None
            self.history = []
            self.error_msg = None

        @staticmethod
        def _prepare_segment(raw_frames, raw_ts, raw_hands):
            # Preserve onset and offset transitions around active hand frames.
            hand_idx = [i for i, hv in enumerate(raw_hands) if hv]
            if hand_idx:
                start_i = max(0, hand_idx[0] - 5)
                end_i = min(len(raw_frames), hand_idx[-1] + 5)
                raw_frames = raw_frames[start_i:end_i]
                raw_ts = raw_ts[start_i:end_i]
            seq = np.stack(raw_frames).astype(np.float32)
            return isl.resample_raw_sequence(seq, timestamps=raw_ts, target_fps=30.0)

        def _run_inference(self, seq_array: np.ndarray, sources_snap):
            try:
                res = isl.predict_from_raw_sequence(
                    bundle,
                    seq_array,
                    allowed_sources=sources_snap,
                )
                with self.lock:
                    self.latest_result = res
                    if res.get("english") and not res.get("low_confidence"):
                        self.history.insert(
                            0,
                            {
                                "time": time.strftime("%H:%M:%S"),
                                "english": res["english"],
                                "marathi": res.get("marathi", ""),
                                "gloss": res.get("gloss", ""),
                                "conf": res.get("confidence", 0.0),
                            },
                        )
                        self.history = self.history[:10]
                if self.speak and res.get("english") and not res.get("low_confidence"):
                    speaker.say(res["english"])
            except Exception as exc:
                with self.lock:
                    self.error_msg = str(exc)
            finally:
                with self.lock:
                    self.is_inferring = False
                    self.status = "READY"

        def trigger_manual_translate(self):
            with self.lock:
                active_cnt = sum(1 for h in self.hand_flags if h)
                if self.is_inferring or len(self.frames) < 10 or active_cnt < 6:
                    return False
                seq = self._prepare_segment(list(self.frames), list(self.timestamps), list(self.hand_flags))
                sources_snap = self.allowed_sources
                self.frames = []
                self.timestamps = []
                self.hand_flags = []
                self.signing_active = False
                self.idle_frames = 0
                self.still_frames = 0
                self.idle_since = None
                self.still_since = None
                self.wrist_hist.clear()
                self.is_inferring = True
                self.status = "TRANSLATING"
                self.error_msg = None
            threading.Thread(
                target=self._run_inference, args=(seq, sources_snap), daemon=True
            ).start()
            return True

        def clear_all(self):
            with self.lock:
                self.pre_roll.clear()
                self.frames = []
                self.timestamps = []
                self.hand_flags = []
                self.signing_active = False
                self.idle_frames = 0
                self.still_frames = 0
                self.idle_since = None
                self.still_since = None
                self.wrist_hist.clear()
                self.latest_result = None
                self.history = []
                self.error_msg = None
                if not self.is_inferring:
                    self.status = "READY"

        def recv(self, frame):
            bgr = frame.to_ndarray(format="bgr24")
            if self.flip_camera_input:
                bgr = cv2.flip(bgr, 1)

            # Downscale high-res webcam feeds to ~640px width for 2x+ FPS matching training resolution.
            h0, w0 = bgr.shape[:2]
            if w0 > 640:
                new_h = max(1, int(round(h0 * (640.0 / w0))))
                bgr = cv2.resize(bgr, (640, new_h), interpolation=cv2.INTER_AREA)

            if self.holistic is None:
                self.holistic = isl.mp.solutions.holistic.Holistic(
                    static_image_mode=False,
                    model_complexity=1,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )

            now = time.monotonic()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feat, result = isl.extract_holistic_frame(rgb, self.holistic)
            _draw_holistic_overlay(bgr, result)

            pose_visible = feat[1629] > 0.5
            left_visible = feat[1631] > 0.5
            right_visible = feat[1632] > 0.5
            hand_visible = left_visible or right_visible

            # Check camera framing distance and wrist resting motion for smart pause detection.
            too_close = False
            wrist_xy = np.array(
                [
                    feat[1503] if left_visible else feat[15 * 3],
                    feat[1504] if left_visible else feat[15 * 3 + 1],
                    feat[1566] if right_visible else feat[16 * 3],
                    feat[1567] if right_visible else feat[16 * 3 + 1],
                ],
                dtype=np.float32,
            )
            hands_low_and_still = False
            if pose_visible:
                sh_w = abs(float(feat[11 * 3]) - float(feat[12 * 3]))
                too_close = sh_w > 0.54
                sh_y = 0.5 * (float(feat[11 * 3 + 1]) + float(feat[12 * 3 + 1]))
                head_y = max(abs(sh_y - float(feat[1])), 0.06)
                # Keep 1.65*head_y below shoulders so chest-transition signs (e.g. good morning) stay active.
                l_low = (not left_visible) or (float(feat[1504]) > sh_y + 1.65 * head_y)
                r_low = (not right_visible) or (float(feat[1567]) > sh_y + 1.65 * head_y)
                if l_low and r_low and len(self.wrist_hist) >= 3:
                    delta = float(np.max(np.abs(wrist_xy - self.wrist_hist[0])))
                    hands_low_and_still = delta < 0.018
            self.wrist_hist.append(wrist_xy)

            seq_to_run = None
            sources_snap = None

            with self.lock:
                self.recent_ts.append(now)
                if len(self.recent_ts) >= 2 and (self.recent_ts[-1] - self.recent_ts[0]) > 0:
                    live_fps = (len(self.recent_ts) - 1) / (self.recent_ts[-1] - self.recent_ts[0])
                else:
                    live_fps = 0.0

                if not self.signing_active:
                    if hand_visible and not hands_low_and_still:
                        self.signing_active = True
                        for pf, pt in self.pre_roll:
                            self.frames.append(pf)
                            self.timestamps.append(pt)
                            self.hand_flags.append(False)
                        self.frames.append(feat)
                        self.timestamps.append(now)
                        self.hand_flags.append(True)
                        self.idle_frames = 0
                        self.still_frames = 0
                        self.idle_since = None
                        self.still_since = None
                        if not self.is_inferring:
                            self.status = "SIGNING"
                    else:
                        self.pre_roll.append((feat, now))
                else:
                    # Record continuous frames during signing so velocity has zero holes.
                    self.frames.append(feat)
                    self.timestamps.append(now)
                    self.hand_flags.append(hand_visible)
                    if hand_visible and not hands_low_and_still:
                        self.idle_frames = 0
                        self.still_frames = 0
                        self.idle_since = None
                        self.still_since = None
                        if not self.is_inferring:
                            self.status = "SIGNING"
                    elif not hand_visible:
                        self.idle_frames += 1
                        if self.idle_since is None:
                            self.idle_since = now
                        self.still_since = None
                    else:
                        self.still_frames += 1
                        if self.still_since is None:
                            self.still_since = now

                active_cnt = sum(1 for hv in self.hand_flags if hv)
                pause_sec = self.pause_frames / 15.0
                idle_elapsed = (now - self.idle_since) if self.idle_since is not None else 0.0
                still_elapsed = (now - self.still_since) if self.still_since is not None else 0.0
                pause_reached = (
                    (self.idle_frames >= self.pause_frames and idle_elapsed >= pause_sec)
                    or (self.still_frames >= max(self.pause_frames + 4, 18) and still_elapsed >= pause_sec + 0.15)
                )
                should_auto = (
                    self.auto_translate
                    and not self.is_inferring
                    and self.signing_active
                    and (
                        (active_cnt >= self.min_frames and pause_reached)
                        or len(self.frames) >= 240
                    )
                )
                if should_auto:
                    seq_to_run = self._prepare_segment(
                        list(self.frames), list(self.timestamps), list(self.hand_flags)
                    )
                    sources_snap = self.allowed_sources
                    self.frames = []
                    self.timestamps = []
                    self.hand_flags = []
                    self.signing_active = False
                    self.idle_frames = 0
                    self.still_frames = 0
                    self.idle_since = None
                    self.still_since = None
                    self.pre_roll.clear()
                    self.is_inferring = True
                    self.status = "TRANSLATING"
                    self.error_msg = None
                elif self.signing_active and active_cnt < self.min_frames and pause_reached:
                    # Discard brief accidental hand flickers cleanly.
                    self.frames = []
                    self.timestamps = []
                    self.hand_flags = []
                    self.signing_active = False
                    self.idle_frames = 0
                    self.still_frames = 0
                    self.idle_since = None
                    self.still_since = None
                    if not self.is_inferring:
                        self.status = "READY"

                buf_len = active_cnt if self.signing_active else 0
                buf_sec = (self.timestamps[-1] - self.timestamps[0]) if (self.signing_active and len(self.timestamps) >= 2) else 0.0
                cur_status = self.status
                last_res = self.latest_result

            if seq_to_run is not None:
                threading.Thread(
                    target=self._run_inference, args=(seq_to_run, sources_snap), daemon=True
                ).start()

            disp = cv2.flip(bgr, 1) if self.mirror_preview else bgr
            h, w = disp.shape[:2]
            overlay = disp.copy()
            cv2.rectangle(overlay, (0, 0), (w, 46), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)

            if cur_status == "SIGNING":
                hud_text = f"SIGNING {buf_sec:.1f}s ({buf_len}fr)"
                hud_color = (110, 231, 183)
            elif cur_status == "TRANSLATING":
                hud_text = "TRANSLATING..."
                hud_color = (252, 211, 77)
            else:
                hud_text = "READY"
                hud_color = (203, 213, 225)

            cv2.putText(disp, hud_text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hud_color, 2)
            track_text = f"P:{'OK' if pose_visible else '-'} L:{'OK' if left_visible else '-'} R:{'OK' if right_visible else '-'} {live_fps:.0f}fps"
            cv2.putText(disp, track_text, (max(210, w - 285), 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1)

            if too_close:
                cv2.putText(disp, "Step back slightly so chest & both hands show", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (251, 191, 36), 2)

            if last_res and last_res.get("english") and not last_res.get("low_confidence"):
                overlay2 = disp.copy()
                cv2.rectangle(overlay2, (0, h - 46), (w, h), (15, 23, 42), -1)
                cv2.addWeighted(overlay2, 0.78, disp, 0.22, 0, disp)
                cv2.putText(disp, last_res["english"][:62], (14, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

            return av.VideoFrame.from_ndarray(disp, format="bgr24")

    with tab_live:
        if not WEBRTC_AVAILABLE:
            st.warning("Live camera requires `streamlit-webrtc` and `av` in your active Python environment.")
        else:
            col_cam, col_live_out = st.columns([1.15, 1.0], gap="large")
            with col_cam:
                st.caption("Click **START**, allow camera access, sign a sentence, and lower your hands for ~1s to auto-translate.")
                ctx = webrtc_streamer(
                    key="signsetu-isl-live",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=ISLLiveProcessor,
                    media_stream_constraints={"video": True, "audio": False},
                    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                    async_processing=True,
                )
                btn_c1, btn_c2 = st.columns(2)
                with btn_c1:
                    if st.button("Translate Buffer Now", type="primary", use_container_width=True):
                        if ctx.video_processor:
                            if not ctx.video_processor.trigger_manual_translate():
                                st.toast("Hold your hands up to capture at least 10 frames first.")
                with btn_c2:
                    if st.button("Clear Live Transcript", use_container_width=True):
                        if ctx.video_processor:
                            ctx.video_processor.clear_all()

            with col_live_out:
                @st.fragment(run_every=0.45)
                def render_isl_live_panel():
                    if not ctx.state.playing:
                        st.markdown(
                            '<span class="ss-status-pill ss-status-idle">Camera Standby</span>',
                            unsafe_allow_html=True,
                        )
                        st.info("Press **START** on the camera panel to begin real-time ISL sentence translation.")
                        return

                    p = ctx.video_processor
                    if not p:
                        return

                    p.auto_translate = auto_translate
                    p.mirror_preview = mirror_preview
                    p.flip_camera_input = flip_camera_input
                    p.pause_frames = pause_frames
                    p.min_frames = min_sign_frames
                    p.allowed_sources = allowed_sources
                    p.speak = speak_on

                    with p.lock:
                        status = p.status
                        buf_len = sum(1 for hv in p.hand_flags if hv) if p.signing_active else 0
                        buf_sec = (p.timestamps[-1] - p.timestamps[0]) if (p.signing_active and len(p.timestamps) >= 2) else 0.0
                        latest = p.latest_result
                        history = list(p.history)
                        err = p.error_msg

                    if status == "SIGNING":
                        st.markdown(
                            f'<span class="ss-status-pill ss-status-signing">Capturing Sign ({buf_sec:.1f}s · {buf_len} fr)</span>',
                            unsafe_allow_html=True,
                        )
                    elif status == "TRANSLATING":
                        st.markdown(
                            '<span class="ss-status-pill ss-status-busy">Translating Phrase...</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<span class="ss-status-pill ss-status-idle">Ready · Raise Hands to Sign</span>',
                            unsafe_allow_html=True,
                        )

                    if err:
                        st.error(f"Live inference error: {err}")

                    if latest:
                        render_isl_prediction_card(latest, speak_on=False, speech_key="live_card", auto_play=False)
                    else:
                        st.markdown(
                            """
                            <div class="ss-card">
                              <div class="ss-card-label">Live Translation</div>
                              <div class="ss-english" style="font-size:1.15rem;color:#94a3b8;">
                                Waiting for your first signed sentence...
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    if history:
                        st.markdown("**Recent Live Translations**")
                        for item in history[:5]:
                            mar = f" · {html.escape(item['marathi'])}" if item["marathi"] else ""
                            st.markdown(
                                f"""
                                <div class="ss-history-item">
                                  <div style="font-weight:700;">{html.escape(item['english'])}{mar}</div>
                                  <div style="font-size:0.78rem;color:#94a3b8;">
                                    {item['time']} · gloss: <code>{html.escape(item['gloss'])}</code> · {item['conf']:.0%}
                                  </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                render_isl_live_panel()

            with st.expander("Supported Live Signs & Sentences Reference", expanded=False):
                st.caption(
                    "For best live accuracy (100% held-out on greetings & common words like `good morning`, `good afternoon`, `hello`, `thank you`), "
                    "open the top-left Menu and choose Recognition Scope -> **61 Everyday (99.2%)**. "
                    "For full multi-word sentences like `how are you` (signed as `hi how you` or `hello how are you`), keep **All 238 Signs**, sign smoothly for ~2.5-4s, and check `Camera feed mirrored` if your left/right hand overlay looks swapped."
                )
                vid61_items = sorted(
                    {
                        info["english"]
                        for info in bundle["lookup"].values()
                        if "vid61" in info.get("sources", set())
                    }
                )
                sent_items = sorted(
                    {
                        info["english"]
                        for info in bundle["lookup"].values()
                        if info.get("sources", set()) & {"islvt", "cslrt"}
                    }
                )
                st.markdown(f"**61 Everyday Signs & Phrases ({len(vid61_items)}):** " + ", ".join(f"`{x}`" for x in vid61_items))
                st.markdown(f"**Sample ISL Sentences ({len(sent_items)} total):** " + ", ".join(f"`{x}`" for x in sent_items[:24]) + ", ...")

    with tab_upload:
        col_up_l, col_up_r = st.columns([1.0, 1.05], gap="large")
        with col_up_l:
            up = st.file_uploader(
                "Upload an Indian Sign Language video",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="isl_upload",
            )
            if up:
                st.video(up)
                run_up = st.button("Translate Uploaded Video", type="primary", use_container_width=True, key="isl_upload_btn")
            else:
                run_up = False
                st.info("Upload an `.mp4`, `.mov`, `.avi`, `.mkv`, or `.webm` video to translate.")

        with col_up_r:
            if up and run_up:
                suffix = os.path.splitext(up.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(up.getbuffer())
                    tmp_path = f.name
                try:
                    with st.spinner("Extracting MediaPipe Holistic landmarks and decoding..."):
                        st.session_state["isl_upload_result"] = isl.predict_from_video(
                            bundle, tmp_path, allowed_sources=allowed_sources
                        )
                except Exception as e:
                    st.error(f"Could not process video: {e}")
                    st.session_state["isl_upload_result"] = None
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            if st.session_state.get("isl_upload_result"):
                render_isl_prediction_card(st.session_state["isl_upload_result"], speak_on, "upload")
            else:
                st.markdown(
                    """
                    <div class="ss-card">
                      <div class="ss-card-label">Video Translation</div>
                      <div class="ss-english" style="font-size:1.15rem;color:#94a3b8;">
                        Upload a signing video on the left and click Translate Uploaded Video.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

else:
    try:
        model = get_digit_model()
    except (OSError, ValueError) as e:
        st.error(str(e))
        st.stop()
    speaker = get_speaker()

    with st.sidebar:
        st.session_state.setdefault("_ss_qs_gap", float(S.SENT_GAP))

        def _adj_gap(delta: float) -> None:
            st.session_state["_ss_qs_gap"] = round(max(1.0, min(5.0, float(st.session_state["_ss_qs_gap"]) + delta)), 1)

        st.button("__ss_dec_gap", on_click=_adj_gap, args=(-0.5,))
        st.button("__ss_inc_gap", on_click=_adj_gap, args=(0.5,))
        gap = st.session_state["_ss_qs_gap"]
        st.caption(f"Trained labels: `{', '.join(S.LABELS)}`")

    _sync_left_menu(
        {
            "title": "Quick Signs Settings",
            "subtitle": f"Digit classes: {', '.join(S.LABELS)}",
            "groups": [
                {
                    "label": "Output Mode",
                    "options": [
                        {"display": "Text on screen", "match": "Text on screen", "active": output_mode == "Text on screen"},
                        {"display": "Text + speech", "match": "Text + speech", "active": output_mode == "Text + speech"},
                    ],
                }
            ],
            "sliders": [
                {
                    "label": "Sentence pause (sec)",
                    "decMatch": "__ss_dec_gap",
                    "incMatch": "__ss_inc_gap",
                    "value": f"{gap:.1f}s",
                },
            ],
        }
    )

    st.markdown(
        """
        <div class="ss-hero">
          <div class="ss-hero-eyebrow">FAST DIGIT CLASSIFIER · 0 TO 10</div>
          <div class="ss-hero-title"><span class="ss-hero-icon">🤟</span><span>SignSetu · Quick Signs (0–10)</span></div>
          <div class="ss-hero-sub">Fast sliding-window hand classifier for digits 0–10 via video upload or live webcam</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_video = st.tabs(["Live Camera", "Upload Video"])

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
            cv2.putText(img, " ".join(self.builder.words)[-40:], (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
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
            st.warning("Live camera requires `streamlit-webrtc` and `av` in your active Python environment.")
        else:
            col_q_l, col_q_r = st.columns([1.15, 1.0], gap="large")
            with col_q_l:
                ctx = webrtc_streamer(
                    key="signsetu-live",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=LiveProcessor,
                    media_stream_constraints={"video": True, "audio": False},
                    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                    async_processing=True,
                )
                if st.button("Clear Live Text", use_container_width=True) and ctx.video_processor:
                    ctx.video_processor.builder.sentences.clear()
                    ctx.video_processor.builder.words.clear()
            with col_q_r:
                @st.fragment(run_every=0.4)
                def render_live_status():
                    if not ctx.state.playing:
                        st.info("Click **START** to begin live digit recognition.")
                        return
                    p = ctx.video_processor
                    if p:
                        p.speak = speak_on
                        p.builder.end_gap = gap
                        text = " ".join(p.builder.sentences)
                        if p.builder.words:
                            text += " " + " ".join(p.builder.words) + " ..."
                        shown = html.escape(text.strip()) if text.strip() else "Waiting for a sign..."
                        st.markdown(
                            f"""
                            <div class="ss-card">
                              <div class="ss-card-label">Live Quick-Sign Output</div>
                              <div class="ss-english">{shown}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                render_live_status()

    with tab_video:
        col_v_l, col_v_r = st.columns([1.0, 1.05], gap="large")
        with col_v_l:
            up = st.file_uploader("Sign language video", type=["mp4", "mov", "avi", "mkv", "webm"])
            mirrored = st.checkbox("My video is already mirrored (selfie view)", value=False)
            run_q = bool(up and st.button("Decode Video", type="primary", use_container_width=True))
            if up:
                st.video(up)

        with col_v_r:
            if up and run_q:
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
                    st.warning("No signs recognised. Make sure hands are clearly visible or toggle mirroring.")
                else:
                    st.markdown(
                        f"""
                        <div class="ss-card">
                          <div class="ss-card-label">Decoded Text</div>
                          <div class="ss-english">{html.escape(text)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.dataframe([{"time (s)": t, "sign": w} for t, w in words], hide_index=True)
                    if speak_on:
                        render_speech_button(text, "digit_upload")
