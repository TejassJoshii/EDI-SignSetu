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

_DIGIT_MODEL_LOCK = threading.Lock()

st.set_page_config(
    page_title="SignSetu — AI Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --ss-bg: #050814;
    --ss-surface: rgba(13, 20, 38, 0.72);
    --ss-surface-strong: rgba(15, 23, 42, 0.88);
    --ss-border: rgba(148, 163, 184, 0.16);
    --ss-border-glow: rgba(56, 189, 248, 0.42);
    --ss-emerald: #34d399;
    --ss-cyan: #38bdf8;
    --ss-indigo: #818cf8;
    --ss-text: #f8fafc;
    --ss-muted: #94a3b8;
}

@keyframes ssAuroraShift {
    0% {
        transform: translate3d(-3%, -2%, 0) scale(1.0) rotate(0deg);
    }
    50% {
        transform: translate3d(3%, 2%, 0) scale(1.07) rotate(6deg);
    }
    100% {
        transform: translate3d(-2%, 3%, 0) scale(1.03) rotate(-4deg);
    }
}

@keyframes ssShine {
    0% { background-position: 200% center; }
    100% { background-position: -200% center; }
}

@keyframes ssFadeSlideUp {
    0% {
        opacity: 0;
        transform: translate3d(0, 14px, 0) scale(0.985);
    }
    100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes ssPopIn {
    0% {
        opacity: 0;
        transform: translate3d(0, 8px, 0) scale(0.9);
    }
    100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes ssPulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.45); }
    50% { box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
}

/* Global Dark Obsidian Canvas + React Bits Aurora & Dot Matrix */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--ss-bg) !important;
    color: var(--ss-text) !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    position: relative;
    overflow-x: hidden;
    background:
        radial-gradient(ellipse 80% 50% at 50% -15%, rgba(16, 185, 129, 0.14), transparent 70%),
        #050814 !important;
}

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: -20%;
    pointer-events: none;
    z-index: 0;
    background:
        radial-gradient(38% 35% at 18% 22%, rgba(16, 185, 129, 0.22), transparent 70%),
        radial-gradient(42% 38% at 84% 18%, rgba(56, 189, 248, 0.19), transparent 72%),
        radial-gradient(40% 36% at 62% 82%, rgba(99, 102, 241, 0.18), transparent 72%);
    filter: blur(55px);
    animation: ssAuroraShift 18s ease-in-out infinite alternate;
}

[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image: radial-gradient(rgba(148, 163, 184, 0.22) 1px, transparent 1px);
    background-size: 26px 26px;
    mask-image: radial-gradient(ellipse 85% 75% at 50% 35%, #000 35%, transparent 100%);
    -webkit-mask-image: radial-gradient(ellipse 85% 75% at 50% 35%, #000 35%, transparent 100%);
}

[data-testid="stHeader"] {
    background: rgba(5, 8, 20, 0.55) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
}

.main .block-container {
    position: relative;
    z-index: 1;
    padding-top: 1.4rem;
    padding-bottom: 2.8rem;
    max-width: 1240px;
}

/* Frosted Glass Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 13, 28, 0.94) 0%, rgba(5, 8, 20, 0.97) 100%) !important;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-right: 1px solid rgba(148, 163, 184, 0.14) !important;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {
    color: #f8fafc !important;
    letter-spacing: -0.01em;
}

[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {
    color: #f1f5f9;
}

[data-testid="stCaptionContainer"] p {
    color: #94a3b8 !important;
}

/* Hero Glass Banner + Shiny Gradient Text */
.ss-hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(600px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(56, 189, 248, 0.14), transparent 55%),
        linear-gradient(135deg, rgba(13, 22, 44, 0.86) 0%, rgba(15, 23, 42, 0.82) 50%, rgba(6, 78, 59, 0.55) 100%);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(52, 211, 153, 0.30);
    border-radius: 22px;
    padding: 1.45rem 1.75rem;
    margin-bottom: 1.3rem;
    color: #f8fafc;
    box-shadow:
        0 18px 45px rgba(2, 6, 23, 0.45),
        inset 0 1px 0 rgba(255, 255, 255, 0.10);
    animation: ssFadeSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-hero-locked {
    background:
        radial-gradient(600px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(129, 140, 248, 0.18), transparent 55%),
        linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(49, 46, 129, 0.72) 55%, rgba(15, 23, 42, 0.88) 100%);
    border-color: rgba(129, 140, 248, 0.36);
}

.ss-hero-admin {
    background:
        radial-gradient(600px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(56, 189, 248, 0.16), transparent 55%),
        linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(30, 27, 75, 0.75) 55%, rgba(15, 118, 110, 0.62) 100%);
    border-color: rgba(56, 189, 248, 0.34);
}

.ss-hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    margin: 0 0 0.3rem 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
    background: linear-gradient(110deg, #ffffff 25%, #6ee7b7 45%, #7dd3fc 60%, #ffffff 80%);
    background-size: 240% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: ssShine 6.5s linear infinite;
}

.ss-hero-icon {
    -webkit-text-fill-color: initial;
    flex-shrink: 0;
    line-height: 1;
}

.ss-hero-sub {
    color: #cbd5e1 !important;
    font-size: 0.98rem;
    margin: 0 0 0.95rem 0;
}

.ss-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.52rem;
}

.ss-badge {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #e2e8f0;
    padding: 0.3rem 0.82rem;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 600;
    backdrop-filter: blur(8px);
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.22s ease;
    animation: ssPopIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-badge:nth-child(1) { animation-delay: 0.05s; }
.ss-badge:nth-child(2) { animation-delay: 0.11s; }
.ss-badge:nth-child(3) { animation-delay: 0.17s; }
.ss-badge:nth-child(4) { animation-delay: 0.23s; }

.ss-badge:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.55);
}

.ss-badge-green {
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(52, 211, 153, 0.48);
    color: #6ee7b7;
}

/* Segmented Frosted Pill Tabs */
.stTabs [data-baseweb="tab-list"] {
    width: fit-content;
    max-width: 100%;
    flex-wrap: wrap;
    gap: 0.4rem;
    background: rgba(15, 23, 42, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 0.32rem;
    backdrop-filter: blur(12px);
    margin-bottom: 0.9rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 0.48rem 1.05rem !important;
    color: #94a3b8 !important;
    font-weight: 600 !important;
    border: 1px solid transparent !important;
    outline: none !important;
    transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #f8fafc !important;
    background: rgba(148, 163, 184, 0.12) !important;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.24), rgba(56, 189, 248, 0.20)) !important;
    color: #ffffff !important;
    border: 1px solid rgba(52, 211, 153, 0.44) !important;
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.16) !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Spotlight Glass Cards */
.ss-card {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(460px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(56, 189, 248, 0.13), transparent 58%),
        linear-gradient(180deg, rgba(15, 23, 42, 0.84), rgba(10, 16, 32, 0.88));
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    color: #f8fafc;
    margin-bottom: 0.95rem;
    box-shadow:
        0 14px 36px rgba(2, 6, 23, 0.38),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease;
    animation: ssFadeSlideUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-card:hover {
    border-color: rgba(56, 189, 248, 0.38);
}

.ss-card-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: #94a3b8;
    font-weight: 700;
    margin-bottom: 0.4rem;
}

.ss-english {
    font-size: 1.62rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.02em;
    line-height: 1.28;
    margin-bottom: 0.48rem;
}

.ss-marathi {
    font-size: 1.18rem;
    font-weight: 600;
    color: #6ee7b7;
    margin-bottom: 0.85rem;
}

.ss-gloss-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.4rem;
    margin-bottom: 0.85rem;
}

.ss-gloss-pill {
    background: rgba(56, 189, 248, 0.13);
    border: 1px solid rgba(56, 189, 248, 0.36);
    color: #7dd3fc;
    padding: 0.22rem 0.65rem;
    border-radius: 9px;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.82rem;
    font-weight: 600;
    transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), background 0.18s ease;
    animation: ssPopIn 0.35s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-gloss-pill:hover {
    transform: translateY(-2px) scale(1.03);
    background: rgba(56, 189, 248, 0.22);
}

.ss-meta-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.55rem;
    margin-top: 0.85rem;
}

.ss-meta-box {
    background: rgba(30, 41, 59, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.52rem 0.6rem;
    text-align: center;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.ss-meta-box:hover {
    border-color: rgba(52, 211, 153, 0.42);
    transform: translateY(-2px);
}

.ss-meta-val {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f8fafc;
}

.ss-meta-key {
    font-size: 0.69rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.ss-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.85rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    margin-bottom: 0.75rem;
    backdrop-filter: blur(8px);
}

.ss-status-signing {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.52);
    color: #6ee7b7;
    animation: ssPulseGlow 1.8s infinite;
}

.ss-status-busy {
    background: rgba(245, 158, 11, 0.18);
    border: 1px solid rgba(251, 191, 36, 0.50);
    color: #fcd34d;
    animation: ssPulseGlow 1.6s infinite;
}

.ss-status-idle {
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}

.ss-history-item {
    background: rgba(15, 23, 42, 0.66);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-left: 3px solid #34d399;
    border-radius: 12px;
    padding: 0.62rem 0.9rem;
    margin-bottom: 0.5rem;
    color: #e2e8f0;
    backdrop-filter: blur(10px);
    animation: ssFadeSlideUp 0.35s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Native Streamlit Widget Glass Polishing */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    border-radius: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, border-color 0.2s ease !important;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, #059669 0%, #0369a1 100%) !important;
    border: 1px solid rgba(110, 231, 183, 0.40) !important;
    color: #ffffff !important;
    box-shadow: 0 8px 22px rgba(5, 150, 105, 0.28) !important;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    transform: translateY(-2px);
    background: linear-gradient(135deg, #10b981 0%, #0284c7 100%) !important;
    box-shadow: 0 12px 28px rgba(14, 165, 233, 0.36) !important;
}

.stButton > button[kind="secondary"],
.stFormSubmitButton > button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondaryFormSubmit"],
.stDownloadButton > button {
    background: rgba(15, 23, 42, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    color: #e2e8f0 !important;
    backdrop-filter: blur(10px);
}

.stButton > button[kind="secondary"]:hover,
.stFormSubmitButton > button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    border-color: rgba(56, 189, 248, 0.5) !important;
    color: #ffffff !important;
}

[data-testid="stMetric"] {
    background:
        radial-gradient(320px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(56, 189, 248, 0.12), transparent 60%),
        rgba(13, 20, 38, 0.74) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-top: 2px solid rgba(52, 211, 153, 0.55) !important;
    border-radius: 14px !important;
    padding: 0.85rem 1rem !important;
    backdrop-filter: blur(14px);
    animation: ssFadeSlideUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
    font-weight: 800 !important;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stForm"],
[data-testid="stExpander"],
[data-testid="stFileUploader"] > section {
    background: rgba(13, 20, 38, 0.68) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(14px);
}

.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background-color: rgba(15, 23, 42, 0.82) !important;
    border-color: rgba(148, 163, 184, 0.24) !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    overflow: hidden;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Progressive-enhancement cursor spotlight tracker (React Bits SpotlightCard effect)
components.html(
    """
    <script>
      (function () {
        const doc = window.parent && window.parent.document;
        if (!doc || doc.__ssSpotlightAttached) return;
        doc.__ssSpotlightAttached = true;
        doc.addEventListener("mousemove", function (e) {
          const cards = doc.querySelectorAll(".ss-card, .ss-hero, [data-testid='stMetric']");
          for (let i = 0; i < cards.length; i++) {
            const rect = cards[i].getBoundingClientRect();
            const x = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 100;
            const y = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * 100;
            cards[i].style.setProperty("--spot-x", x.toFixed(1) + "%");
            cards[i].style.setProperty("--spot-y", y.toFixed(1) + "%");
          }
        }, { passive: true });
      })();
    </script>
    """,
    height=0,
)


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
            background:#059669;color:#fff;border:none;border-radius:10px;
            padding:8px 16px;font-size:14px;font-weight:600;cursor:pointer;">
            🔊 Speak translation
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
        st.warning("Low confidence match — sit slightly back so head, chest, and both hands are clearly framed, then pause briefly after signing.")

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
    portal_options = ["👤 User Translator"]
    if os.environ.get("SIGNSETU_PORTAL", "").strip().lower() != "user":
        portal_options.append("🔒 Admin Studio")
    portal_mode = st.radio(
        "Interface Mode",
        portal_options,
        index=0,
        help="User Translator is open to all users. Admin Studio requires administrator login.",
    )
    st.divider()

if portal_mode == "👤 User Translator":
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
    speak_on = False

if portal_mode == "🔒 Admin Studio":
    if not st.session_state.get("admin_authenticated", False):
        st.markdown(
            """
            <div class="ss-hero ss-hero-locked">
              <div class="ss-hero-title"><span class="ss-hero-icon">🔒</span><span>Admin Studio Locked</span></div>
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
                submitted = st.form_submit_button("🔓 Unlock Admin Studio", type="primary", use_container_width=True)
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
        st.success(f"🔓 Signed in as `{st.session_state.get('admin_user', 'admin')}`")
        if st.button("🔒 Lock / Log Out Admin", use_container_width=True):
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
        if st.button("♻️ Reload Model & Cache", use_container_width=True):
            get_isl_bundle.clear()
            get_isl_split_rows.clear()
            st.rerun()
        with st.expander("🔑 Change Admin Password", expanded=False):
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
        st.divider()
        st.caption(f"Dataset dir: `{isl.BASE}`")
        st.caption(f"Weights: `{os.path.basename(ckpt_info['path'])}` ({ckpt_info['size_mb']} MB)")
        st.caption(f"Updated: `{ckpt_info['updated']}`")

    st.markdown(
        f"""
        <div class="ss-hero ss-hero-admin">
          <div class="ss-hero-title"><span class="ss-hero-icon">🛠️</span><span>SignSetu · Admin Studio</span></div>
          <div class="ss-hero-sub">Dataset inspection, custom video ingestion, model training &amp; held-out clip evaluation</div>
          <div class="ss-badges">
            <span class="ss-badge ss-badge-green">{len(meta_df)} Total Clips</span>
            <span class="ss-badge">{len(splits['train'])} Train / {len(splits['validation'])} Val / {len(splits['test'])} Test</span>
            <span class="ss-badge">{int(meta_df['gloss'].nunique()) if not meta_df.empty else 0} Classes &amp; Sentences</span>
            <span class="ss-badge">{len(vocab_map)} Gloss Tokens</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_ds_stats, tab_add_data, tab_train, tab_ds_eval = st.tabs(
        ["📊 Dataset Overview", "➕ Add Training Data", "🚀 Model Training", "🧪 Dataset Explorer"]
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
                    "⬇️ Download metadata.csv",
                    data=mf.read(),
                    file_name="metadata.csv",
                    mime="text/csv",
                )

    with tab_add_data:
        col_add_l, col_add_r = st.columns([1.1, 1.0], gap="large")
        with col_add_l:
            st.markdown("#### Upload New Labeled ISL Video Clip")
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
            new_vid = st.file_uploader(
                "Upload Training Video",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="admin_add_vid",
            )
            add_btn = st.button(
                "➕ Extract Landmarks & Add Clip",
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
                        f"Retrain the model in the **Model Training** tab to learn this sample."
                    )
                except Exception as exc:
                    st.error(f"Could not add video clip: {exc}")
                finally:
                    if os.path.exists(tmp_vid_path):
                        os.remove(tmp_vid_path)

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
                if st.button("🗑️ Remove Selected Custom Clip", use_container_width=True):
                    if admin_utils.delete_custom_sample(del_target, isl.BASE):
                        get_isl_split_rows.clear()
                        st.success(f"Removed `{del_target}`.")
                        st.rerun()

    with tab_train:
        col_tr_l, col_tr_r = st.columns([0.95, 1.25], gap="large")
        with col_tr_l:
            st.markdown("#### Training Configuration")
            tr_epochs = st.slider("Epochs", 5, 100, 70, 5)
            tr_batch = st.selectbox("Batch Size", [8, 16, 32], index=1)
            tr_lr = st.number_input("Peak Learning Rate", min_value=0.0002, max_value=0.01, value=0.0025, step=0.0005, format="%.4f")
            tr_patience = st.slider("Early Stopping Patience", 8, 35, 22, 2)

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if st.button(
                    "🚀 Start Training",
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
                        )
                        st.success(f"Training started in background (PID {pid}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not start training: {exc}")
            with b_col2:
                if st.button(
                    "⏹️ Stop Training",
                    use_container_width=True,
                    disabled=not train_status["running"],
                ):
                    admin_utils.stop_training_job()
                    st.warning("Stopped active training process.")
                    st.rerun()

            if st.button("♻️ Reload Latest Checkpoint into App", use_container_width=True):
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
                        f'<span class="ss-status-pill ss-status-busy">● Training Running (PID {st_now["pid"]})</span>',
                        unsafe_allow_html=True,
                    )
                    if st_now["max_epochs"] > 0:
                        st.progress(min(1.0, st_now["latest_epoch"] / st_now["max_epochs"]), text=f"Epoch {st_now['latest_epoch']} / {st_now['max_epochs']}")
                else:
                    st.markdown(
                        '<span class="ss-status-pill ss-status-idle">● Trainer Idle</span>',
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
        pause_frames = st.slider("Pause threshold (frames)", 6, 30, 14, 2)
        min_sign_frames = st.slider("Minimum active hand frames", 10, 40, 16, 2)
        st.divider()
        st.caption(f"Dataset: `{bundle['base_dir']}`")
        st.caption(f"Checkpoint: `{os.path.basename(bundle['checkpoint'])}`")

    st.markdown(
        f"""
        <div class="ss-hero">
          <div class="ss-hero-title"><span class="ss-hero-icon">🤟</span><span>SignSetu</span></div>
          <div class="ss-hero-sub">Real-time Indian Sign Language to English &amp; Marathi translation</div>
          <div class="ss-badges">
            <span class="ss-badge ss-badge-green">{num_sentences} ISL Classes &amp; Sentences</span>
            <span class="ss-badge">{num_vocab} Gloss Tokens</span>
            <span class="ss-badge">272-Dim View-Invariant Features</span>
            <span class="ss-badge">ISLVT + CSLRT + 61-Class ISL</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_upload = st.tabs(
        ["📹 Live ISL Translation", "📁 Upload ISL Video"]
    )

    class ISLLiveProcessor(VideoProcessorBase):
        def __init__(self):
            self.holistic = None
            self.lock = threading.Lock()
            self.pre_roll = deque(maxlen=4)
            self.frames = []
            self.timestamps = []
            self.hand_flags = []
            self.signing_active = False
            self.idle_frames = 0
            self.still_frames = 0
            self.prev_wrist_xy = None
            self.recent_ts = deque(maxlen=25)
            self.auto_translate = True
            self.mirror_preview = True
            self.flip_camera_input = False
            self.pause_frames = 14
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
            # Trim long leading/trailing non-hand idle tails while preserving continuous frames.
            hand_idx = [i for i, hv in enumerate(raw_hands) if hv]
            if hand_idx:
                start_i = max(0, hand_idx[0] - 2)
                end_i = min(len(raw_frames), hand_idx[-1] + 3)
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
                self.prev_wrist_xy = None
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
                l_low = (not left_visible) or (float(feat[1504]) > sh_y + 1.35 * head_y)
                r_low = (not right_visible) or (float(feat[1567]) > sh_y + 1.35 * head_y)
                if l_low and r_low and self.prev_wrist_xy is not None:
                    delta = float(np.max(np.abs(wrist_xy - self.prev_wrist_xy)))
                    hands_low_and_still = delta < 0.012
            self.prev_wrist_xy = wrist_xy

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
                        if not self.is_inferring:
                            self.status = "SIGNING"
                    elif not hand_visible:
                        self.idle_frames += 1
                    else:
                        self.still_frames += 1

                active_cnt = sum(1 for hv in self.hand_flags if hv)
                pause_reached = (
                    self.idle_frames >= self.pause_frames
                    or self.still_frames >= max(self.pause_frames + 4, 18)
                )
                should_auto = (
                    self.auto_translate
                    and not self.is_inferring
                    and self.signing_active
                    and (
                        (active_cnt >= self.min_frames and pause_reached)
                        or len(self.frames) >= 220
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
                    if not self.is_inferring:
                        self.status = "READY"

                buf_len = active_cnt if self.signing_active else 0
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
                hud_text = f"SIGNING ({buf_len}fr)"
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
                    if st.button("⚡ Translate Buffer Now", type="primary", use_container_width=True):
                        if ctx.video_processor:
                            if not ctx.video_processor.trigger_manual_translate():
                                st.toast("Hold your hands up to capture at least 10 frames first.")
                with btn_c2:
                    if st.button("🗑️ Clear Live Transcript", use_container_width=True):
                        if ctx.video_processor:
                            ctx.video_processor.clear_all()

            with col_live_out:
                @st.fragment(run_every=0.45)
                def render_isl_live_panel():
                    if not ctx.state.playing:
                        st.markdown(
                            '<span class="ss-status-pill ss-status-idle">● Camera Standby</span>',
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
                        latest = p.latest_result
                        history = list(p.history)
                        err = p.error_msg

                    if status == "SIGNING":
                        st.markdown(
                            f'<span class="ss-status-pill ss-status-signing">● Capturing Sign ({buf_len} frames)</span>',
                            unsafe_allow_html=True,
                        )
                    elif status == "TRANSLATING":
                        st.markdown(
                            '<span class="ss-status-pill ss-status-busy">● Translating Phrase...</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<span class="ss-status-pill ss-status-idle">● Ready · Raise Hands to Sign</span>',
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

            with st.expander("📖 Supported Live Signs & Sentences Reference", expanded=False):
                st.caption("For the highest live accuracy (~99%), select **61 Everyday Signs & Phrases** in the left sidebar, sit at arm's length so head + chest + both hands show clearly, sign naturally (~2–4 s), then lower hands out of view.")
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
        gap = st.slider(
            "Pause that ends a sentence (seconds)",
            1.0,
            5.0,
            S.SENT_GAP,
            0.5,
            help="After this long with no new sign, the words so far become one sentence.",
        )
        st.caption(f"Trained labels: `{', '.join(S.LABELS)}`")

    st.markdown(
        """
        <div class="ss-hero">
          <div class="ss-hero-title"><span class="ss-hero-icon">🤟</span><span>SignSetu · Quick Signs (0–10)</span></div>
          <div class="ss-hero-sub">Fast sliding-window hand classifier for digits 0–10 via video upload or live webcam</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_video = st.tabs(["📷 Live Camera", "📁 Upload Video"])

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
                if st.button("🗑️ Clear Live Text", use_container_width=True) and ctx.video_processor:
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
