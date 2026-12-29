"""
signsetu_ui.py
UI theme CSS and React Bits-inspired interactive visual modules (<DarkVeil /> WebGL2 background
and left-docked <StaggeredMenu /> GSAP navigation drawer) adapted cleanly for SignSetu's
Streamlit runtime with luxury typography, purple DarkVeil shades, golden accents,
ambient floating particles, scrolling telemetry marquee, and spring-staggered animations.
"""

import json
import streamlit.components.v1 as components


def get_signsetu_css() -> str:
    """Return global luxury dark-purple + royal-gold CSS above WebGL2 DarkVeil canvas."""
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Outfit:wght@400;500;600;700&family=Cormorant+Garamond:ital,wght@0,600;0,700;1,600&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --ss-bg: #070514;
    --ss-surface: rgba(17, 13, 38, 0.76);
    --ss-surface-strong: rgba(20, 15, 44, 0.92);
    --ss-border: rgba(167, 139, 250, 0.22);
    --ss-border-gold: rgba(251, 191, 36, 0.42);
    --ss-purple: #a855f7;
    --ss-lavender: #c084fc;
    --ss-gold: #fbbf24;
    --ss-gold-soft: #fde68a;
    --ss-gold-deep: #f59e0b;
    --ss-text: #f8fafc;
    --ss-muted: #cbd5e1;
}

@keyframes ssShine {
    0% { background-position: 220% center; }
    100% { background-position: -220% center; }
}

@keyframes ssBlurSlideUp {
    0% {
        opacity: 0;
        filter: blur(8px);
        transform: translate3d(0, 18px, 0) scale(0.985);
    }
    100% {
        opacity: 1;
        filter: blur(0px);
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes ssPopSpring {
    0% {
        opacity: 0;
        transform: translate3d(0, 10px, 0) scale(0.86);
    }
    70% {
        opacity: 1;
        transform: translate3d(0, -2px, 0) scale(1.03);
    }
    100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes ssPulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(251, 191, 36, 0.45); }
    50% { box-shadow: 0 0 0 8px rgba(251, 191, 36, 0); }
}

@keyframes ssOrbPulse {
    0%, 100% { transform: scale(1); opacity: 0.95; }
    50% { transform: scale(1.42); opacity: 0.45; }
}

@keyframes ssBorderSweep {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes ssMarqueeScroll {
    0% { transform: translate3d(0%, 0, 0); }
    100% { transform: translate3d(-50%, 0, 0); }
}

@keyframes ssFloatMote {
    0% {
        transform: translate3d(0, 0, 0) scale(0.8);
        opacity: 0;
    }
    15% {
        opacity: 0.72;
    }
    85% {
        opacity: 0.55;
    }
    100% {
        transform: translate3d(var(--drift-x, 18px), -105vh, 0) scale(1.15);
        opacity: 0;
    }
}

/* Global Obsidian-Purple Base */
html, body {
    background-color: var(--ss-bg) !important;
    color: var(--ss-text) !important;
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;
    letter-spacing: 0.005em;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: transparent !important;
    color: var(--ss-text) !important;
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stMain"] {
    position: relative;
    z-index: 2;
    background: transparent !important;
}

[data-testid="stHeader"] {
    background: rgba(7, 5, 20, 0.42) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid rgba(251, 191, 36, 0.12);
    z-index: 10 !important;
}

/* Completely remove top-right toolbar AND hide native Streamlit sidebar visually (controlled from unified left StaggeredMenu) */
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
#MainMenu {
    display: none !important;
    visibility: hidden !important;
}

[data-testid="stSidebar"] {
    position: fixed !important;
    left: -9999px !important;
    top: 0 !important;
    width: 320px !important;
    height: 100vh !important;
    opacity: 0 !important;
    z-index: -10 !important;
    overflow: hidden !important;
}

.main .block-container {
    position: relative;
    z-index: 2;
    padding-top: 1.55rem;
    padding-bottom: 2.8rem;
    max-width: 1240px;
}

/* Collapse zero-height helper iframes cleanly */
[data-testid="stElementContainer"]:has(iframe[height="0"]),
div:has(> iframe[height="0"]) {
    margin: 0 !important;
    padding: 0 !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

/* Ambient fallback layer beneath WebGL2 canvas */
#ss-darkveil-root {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    bottom: 0 !important;
    width: 100% !important;
    height: 100% !important;
    z-index: 0 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    background:
        radial-gradient(ellipse 75% 55% at 50% 10%, rgba(107, 18, 255, 0.18), transparent 72%),
        #070514;
}

#ss-darkveil-root .dark-veil-canvas {
    position: absolute !important;
    inset: 0 !important;
    display: block !important;
    width: 100% !important;
    height: 100% !important;
}

/* Ambient floating golden/lavender motes layer */
#ss-ambient-motes {
    position: fixed;
    inset: 0;
    z-index: 1;
    pointer-events: none;
    overflow: hidden;
}

.ss-mote {
    position: absolute;
    bottom: -24px;
    border-radius: 50%;
    pointer-events: none;
    animation: ssFloatMote var(--dur, 14s) linear var(--delay, 0s) infinite;
}

/* Frosted Glass Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(11, 8, 28, 0.94) 0%, rgba(7, 5, 20, 0.97) 100%) !important;
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border-right: 1px solid rgba(251, 191, 36, 0.20) !important;
    z-index: 20 !important;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {
    font-family: 'Syne', sans-serif !important;
    color: var(--ss-gold-soft) !important;
    letter-spacing: -0.025em;
}

[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label {
    color: #f1f5f9;
}

[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {
    font-family: 'Syne', sans-serif !important;
    color: var(--ss-gold-soft) !important;
    letter-spacing: -0.025em;
}

[data-testid="stCaptionContainer"] p {
    color: #a5b4fc !important;
}

/* Hero Glass Banner + Golden Shiny Space Grotesk Title + Animated Border + Ticker */
.ss-hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(620px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(251, 191, 36, 0.14), transparent 55%),
        radial-gradient(560px circle at 85% 85%, rgba(139, 92, 246, 0.22), transparent 60%),
        linear-gradient(135deg, rgba(16, 12, 42, 0.85) 0%, rgba(29, 19, 64, 0.80) 52%, rgba(91, 33, 182, 0.54) 100%);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(251, 191, 36, 0.28);
    border-radius: 22px;
    padding: 1.55rem 1.85rem 1.25rem 1.85rem;
    margin-bottom: 1.35rem;
    color: #f8fafc;
    transform-style: preserve-3d;
    transform: perspective(1000px) rotateX(var(--tilt-x, 0deg)) rotateY(var(--tilt-y, 0deg));
    transition: transform 0.22s ease-out, box-shadow 0.25s ease;
    box-shadow:
        0 20px 50px rgba(4, 2, 18, 0.55),
        inset 0 1px 0 rgba(253, 230, 138, 0.14);
    animation: ssBlurSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    padding: 1px;
    border-radius: 22px;
    background: linear-gradient(120deg, rgba(251, 191, 36, 0.60), rgba(168, 85, 247, 0.22), rgba(253, 230, 138, 0.48), rgba(139, 92, 246, 0.25));
    background-size: 250% 250%;
    animation: ssBorderSweep 8s ease infinite;
    -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    pointer-events: none;
}

.ss-hero-locked {
    background:
        radial-gradient(600px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(251, 191, 36, 0.15), transparent 55%),
        linear-gradient(135deg, rgba(16, 12, 42, 0.86) 0%, rgba(55, 34, 118, 0.72) 55%, rgba(16, 12, 42, 0.88) 100%);
    border-color: rgba(251, 191, 36, 0.34);
}

.ss-hero-admin {
    background:
        radial-gradient(600px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(251, 191, 36, 0.15), transparent 55%),
        linear-gradient(135deg, rgba(16, 12, 42, 0.86) 0%, rgba(49, 46, 129, 0.74) 52%, rgba(126, 34, 206, 0.58) 100%);
    border-color: rgba(251, 191, 36, 0.34);
}

.ss-hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    color: var(--ss-gold);
    margin-bottom: 0.32rem;
    text-transform: uppercase;
    animation: ssBlurSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.65rem;
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.08;
    margin: 0 0 0.42rem 0;
    display: flex;
    align-items: center;
    gap: 0.65rem;
    background: linear-gradient(110deg, #fffbeb 15%, #fde68a 35%, #f59e0b 52%, #e9d5ff 68%, #fffbeb 88%);
    background-size: 260% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: ssShine 6.2s linear infinite;
}

.ss-hero-icon {
    -webkit-text-fill-color: initial;
    flex-shrink: 0;
    line-height: 1;
    display: inline-flex;
    align-items: center;
}

.ss-hero-sub {
    font-family: 'Cormorant Garamond', Georgia, serif;
    color: #e9d5ff !important;
    font-size: 1.24rem;
    font-style: italic;
    font-weight: 600;
    letter-spacing: 0.015em;
    margin: 0 0 1.05rem 0;
    animation: ssBlurSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.08s both;
}

.ss-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.56rem;
}

.ss-badge {
    background: rgba(17, 13, 38, 0.76);
    border: 1px solid rgba(167, 139, 250, 0.28);
    color: #f1f5f9;
    padding: 0.34rem 0.88rem;
    border-radius: 999px;
    font-family: 'Outfit', sans-serif;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.015em;
    backdrop-filter: blur(8px);
    transition: transform 0.26s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.22s ease, box-shadow 0.22s ease;
    animation: ssPopSpring 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-badge:nth-child(1) { animation-delay: 0.08s; }
.ss-badge:nth-child(2) { animation-delay: 0.15s; }
.ss-badge:nth-child(3) { animation-delay: 0.22s; }
.ss-badge:nth-child(4) { animation-delay: 0.29s; }

.ss-badge:hover {
    transform: translateY(-3px) scale(1.03);
    border-color: rgba(251, 191, 36, 0.62);
    box-shadow: 0 6px 18px rgba(251, 191, 36, 0.14);
}

.ss-badge-green {
    background: linear-gradient(135deg, rgba(251, 191, 36, 0.18), rgba(139, 92, 246, 0.24));
    border-color: rgba(251, 191, 36, 0.55);
    color: #fde68a;
}

/* Continuous Moving Telemetry Marquee inside Heroes */
.ss-marquee-wrap {
    margin-top: 1.05rem;
    padding-top: 0.72rem;
    border-top: 1px solid rgba(251, 191, 36, 0.16);
    overflow: hidden;
    mask-image: linear-gradient(to right, transparent, #000 8%, #000 92%, transparent);
    -webkit-mask-image: linear-gradient(to right, transparent, #000 8%, #000 92%, transparent);
}

.ss-marquee-track {
    display: flex;
    align-items: center;
    gap: 1.35rem;
    width: max-content;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    color: #cbd5e1;
    animation: ssMarqueeScroll 26s linear infinite;
}

.ss-marquee-track .ss-dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--ss-gold);
    box-shadow: 0 0 8px rgba(251, 191, 36, 0.75);
    display: inline-block;
}

/* Segmented Frosted Pill Tabs */
.stTabs [data-baseweb="tab-list"] {
    width: fit-content;
    max-width: 100%;
    flex-wrap: wrap;
    gap: 0.42rem;
    background: rgba(17, 13, 38, 0.84);
    border: 1px solid rgba(167, 139, 250, 0.25);
    border-radius: 14px;
    padding: 0.34rem;
    backdrop-filter: blur(12px);
    margin-bottom: 0.95rem;
    animation: ssBlurSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) 0.10s both;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Syne', sans-serif !important;
    border-radius: 10px !important;
    padding: 0.50rem 1.15rem !important;
    color: #cbd5e1 !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    border: 1px solid transparent !important;
    outline: none !important;
    transition: all 0.24s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #fde68a !important;
    background: rgba(139, 92, 246, 0.16) !important;
    transform: translateY(-1px);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.32), rgba(251, 191, 36, 0.16)) !important;
    color: #fde68a !important;
    border: 1px solid rgba(251, 191, 36, 0.50) !important;
    box-shadow: 0 4px 16px rgba(251, 191, 36, 0.15) !important;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Spotlight Glass Cards + Subtle Micro-Tilt */
.ss-card {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(480px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(251, 191, 36, 0.13), transparent 58%),
        linear-gradient(180deg, rgba(17, 13, 38, 0.82), rgba(10, 7, 24, 0.88));
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(167, 139, 250, 0.24);
    border-radius: 18px;
    padding: 1.40rem 1.50rem;
    color: #f8fafc;
    margin-bottom: 1rem;
    transform: perspective(1000px) rotateX(var(--tilt-x, 0deg)) rotateY(var(--tilt-y, 0deg));
    box-shadow:
        0 14px 36px rgba(4, 2, 18, 0.45),
        inset 0 1px 0 rgba(253, 230, 138, 0.08);
    transition: transform 0.24s ease-out, border-color 0.25s ease, box-shadow 0.25s ease;
    animation: ssBlurSlideUp 0.50s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-card:hover {
    border-color: rgba(251, 191, 36, 0.45);
    box-shadow:
        0 18px 42px rgba(4, 2, 18, 0.55),
        0 0 24px rgba(139, 92, 246, 0.16);
}

.ss-card-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--ss-gold);
    font-weight: 700;
    margin-bottom: 0.42rem;
}

.ss-english {
    font-family: 'Syne', sans-serif;
    font-size: 1.84rem;
    font-weight: 700;
    color: #fffbeb;
    letter-spacing: -0.025em;
    line-height: 1.22;
    margin-bottom: 0.5rem;
}

.ss-marathi {
    font-size: 1.20rem;
    font-weight: 600;
    color: #fde68a;
    margin-bottom: 0.88rem;
}

.ss-gloss-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.42rem;
    margin-bottom: 0.90rem;
}

.ss-gloss-pill {
    background: rgba(139, 92, 246, 0.18);
    border: 1px solid rgba(251, 191, 36, 0.35);
    color: #fde68a;
    padding: 0.24rem 0.68rem;
    border-radius: 9px;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.82rem;
    font-weight: 600;
    transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1), background 0.18s ease, border-color 0.18s ease;
    animation: ssPopSpring 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-gloss-pill:nth-child(1) { animation-delay: 0.04s; }
.ss-gloss-pill:nth-child(2) { animation-delay: 0.09s; }
.ss-gloss-pill:nth-child(3) { animation-delay: 0.14s; }
.ss-gloss-pill:nth-child(4) { animation-delay: 0.19s; }
.ss-gloss-pill:nth-child(5) { animation-delay: 0.24s; }
.ss-gloss-pill:nth-child(6) { animation-delay: 0.29s; }

.ss-gloss-pill:hover {
    transform: translateY(-2px) scale(1.05);
    background: rgba(251, 191, 36, 0.18);
    border-color: rgba(251, 191, 36, 0.68);
}

.ss-meta-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.58rem;
    margin-top: 0.88rem;
}

.ss-meta-box {
    background: rgba(30, 24, 62, 0.64);
    border: 1px solid rgba(167, 139, 250, 0.20);
    border-radius: 12px;
    padding: 0.55rem 0.62rem;
    text-align: center;
    transition: border-color 0.22s ease, transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1);
    animation: ssPopSpring 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-meta-box:nth-child(1) { animation-delay: 0.05s; }
.ss-meta-box:nth-child(2) { animation-delay: 0.10s; }
.ss-meta-box:nth-child(3) { animation-delay: 0.15s; }
.ss-meta-box:nth-child(4) { animation-delay: 0.20s; }

.ss-meta-box:hover {
    border-color: rgba(251, 191, 36, 0.56);
    transform: translateY(-3px);
}

.ss-meta-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.12rem;
    font-weight: 700;
    color: #fde68a;
}

.ss-meta-key {
    font-size: 0.69rem;
    color: #cbd5e1;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.ss-status-pill {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 0.52rem;
    padding: 0.38rem 0.92rem;
    border-radius: 999px;
    font-family: 'Syne', sans-serif;
    font-size: 0.84rem;
    font-weight: 700;
    letter-spacing: 0.015em;
    margin-bottom: 0.78rem;
    backdrop-filter: blur(10px);
    animation: ssPopSpring 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-status-pill::before {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
    animation: ssOrbPulse 1.6s ease-in-out infinite;
}

.ss-status-signing {
    background: rgba(139, 92, 246, 0.24);
    border: 1px solid rgba(251, 191, 36, 0.55);
    color: #fde68a;
    animation: ssPulseGlow 1.8s infinite;
}

.ss-status-busy {
    background: rgba(245, 158, 11, 0.20);
    border: 1px solid rgba(251, 191, 36, 0.58);
    color: #fcd34d;
    animation: ssPulseGlow 1.6s infinite;
}

.ss-status-idle {
    background: rgba(139, 92, 246, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.32);
    color: #fde68a;
}

.ss-history-item {
    background: rgba(17, 13, 38, 0.70);
    border: 1px solid rgba(167, 139, 250, 0.18);
    border-left: 3px solid var(--ss-gold);
    border-radius: 12px;
    padding: 0.65rem 0.92rem;
    margin-bottom: 0.52rem;
    color: #f1f5f9;
    backdrop-filter: blur(10px);
    transition: transform 0.2s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.2s ease;
    animation: ssBlurSlideUp 0.40s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ss-history-item:hover {
    transform: translateX(4px);
    border-color: rgba(251, 191, 36, 0.42);
}

/* Native Streamlit Widget Glass Polishing */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    font-family: 'Syne', sans-serif !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    transition: transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.22s ease, border-color 0.22s ease !important;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, #7c3aed 0%, #4c1d95 100%) !important;
    border: 1px solid rgba(251, 191, 36, 0.48) !important;
    color: #fef3c7 !important;
    box-shadow: 0 8px 22px rgba(107, 18, 255, 0.30) !important;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    transform: translateY(-2px) scale(1.015);
    background: linear-gradient(135deg, #9333ea 0%, #6d28d9 100%) !important;
    border-color: rgba(251, 191, 36, 0.80) !important;
    color: #ffffff !important;
    box-shadow: 0 12px 30px rgba(251, 191, 36, 0.22) !important;
}

.stButton > button[kind="secondary"],
.stFormSubmitButton > button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondaryFormSubmit"],
.stDownloadButton > button {
    background: rgba(17, 13, 38, 0.74) !important;
    border: 1px solid rgba(167, 139, 250, 0.28) !important;
    color: #f1f5f9 !important;
    backdrop-filter: blur(10px);
}

.stButton > button[kind="secondary"]:hover,
.stFormSubmitButton > button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    border-color: rgba(251, 191, 36, 0.58) !important;
    color: #fde68a !important;
}

[data-testid="stMetric"] {
    background:
        radial-gradient(320px circle at var(--spot-x, 50%) var(--spot-y, 20%), rgba(251, 191, 36, 0.13), transparent 60%),
        rgba(17, 13, 38, 0.78) !important;
    border: 1px solid rgba(167, 139, 250, 0.22) !important;
    border-top: 2px solid rgba(251, 191, 36, 0.70) !important;
    border-radius: 14px !important;
    padding: 0.90rem 1.05rem !important;
    backdrop-filter: blur(14px);
    transition: transform 0.25s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.22s ease;
    animation: ssBlurSlideUp 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: rgba(251, 191, 36, 0.52) !important;
}

[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    color: #fde68a !important;
    font-weight: 700 !important;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

[data-testid="stForm"],
[data-testid="stExpander"],
[data-testid="stFileUploader"] > section {
    background: rgba(17, 13, 38, 0.72) !important;
    border: 1px solid rgba(167, 139, 250, 0.22) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(14px);
    animation: ssBlurSlideUp 0.50s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background-color: rgba(15, 11, 34, 0.84) !important;
    border-color: rgba(167, 139, 250, 0.28) !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(251, 191, 36, 0.20);
    border-radius: 14px;
    overflow: hidden;
}

/* React Bits <StaggeredMenu position="left" /> Floating Drawer (Left Side Only) */
.ss-staggered-nav.staggered-menu-wrapper {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    z-index: 1000050;
    pointer-events: none;
}

.ss-staggered-nav .staggered-menu-header {
    position: fixed;
    top: 12px;
    left: 16px;
    right: auto;
    width: auto;
    display: flex;
    align-items: center;
    justify-content: flex-start;
    gap: 0.75rem;
    padding: 0;
    background: transparent;
    pointer-events: none;
    z-index: 30;
    transition: left 0.32s cubic-bezier(0.22, 1, 0.36, 1);
}

.ss-staggered-nav[data-open="true"] .staggered-menu-header {
    left: 24px;
}

.ss-staggered-nav .staggered-menu-header > * {
    pointer-events: auto;
}

.ss-staggered-nav .sm-toggle {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.50rem 1.06rem;
    background: linear-gradient(135deg, rgba(24, 18, 54, 0.88), rgba(14, 10, 32, 0.90));
    border: 1px solid rgba(251, 191, 36, 0.48);
    border-radius: 999px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    cursor: pointer;
    color: #fde68a;
    font-family: 'Syne', sans-serif;
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    line-height: 1;
    box-shadow: 0 8px 24px rgba(4, 2, 18, 0.48), 0 0 18px rgba(139, 92, 246, 0.18);
    transition: border-color 0.2s ease, transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1), background 0.2s ease;
}

.ss-staggered-nav .sm-toggle:hover {
    border-color: rgba(251, 191, 36, 0.85);
    background: linear-gradient(135deg, rgba(38, 28, 82, 0.95), rgba(20, 14, 48, 0.95));
    transform: translateY(-1px) scale(1.03);
}

.ss-staggered-nav .sm-toggle-textWrap {
    position: relative;
    display: inline-block;
    height: 1em;
    min-width: 3.1em;
    overflow: hidden;
    white-space: nowrap;
}

.ss-staggered-nav .sm-toggle-textInner {
    display: flex;
    flex-direction: column;
    line-height: 1;
}

.ss-staggered-nav .sm-toggle-line {
    display: block;
    height: 1em;
    line-height: 1;
}

.ss-staggered-nav .sm-icon {
    position: relative;
    width: 13px;
    height: 13px;
    flex: 0 0 13px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    will-change: transform;
}

.ss-staggered-nav .sm-icon-line {
    position: absolute;
    left: 50%;
    top: 50%;
    width: 100%;
    height: 2px;
    background: currentColor;
    border-radius: 2px;
    transform: translate(-50%, -50%);
    will-change: transform;
}

.ss-staggered-nav .sm-prelayers {
    position: fixed;
    top: 0;
    left: 0;
    right: auto;
    bottom: 0;
    width: clamp(300px, 34vw, 420px);
    pointer-events: none;
    z-index: 12;
}

.ss-staggered-nav .sm-prelayer {
    position: absolute;
    top: 0;
    left: 0;
    right: auto;
    height: 100%;
    width: 100%;
}

.ss-staggered-nav .staggered-menu-panel {
    position: fixed;
    top: 0;
    left: 0;
    right: auto;
    width: clamp(300px, 34vw, 420px);
    height: 100vh;
    background:
        radial-gradient(420px circle at 20% 15%, rgba(139, 92, 246, 0.16), transparent 60%),
        rgba(9, 6, 26, 0.96);
    border-right: 1px solid rgba(251, 191, 36, 0.28);
    backdrop-filter: blur(28px);
    -webkit-backdrop-filter: blur(28px);
    display: flex;
    flex-direction: column;
    padding: 3.85rem 1.55rem 1.25rem 1.55rem;
    overflow-y: auto;
    z-index: 20;
    pointer-events: auto;
    box-shadow: 20px 0 54px rgba(4, 2, 18, 0.78);
}

.ss-staggered-nav:not([data-open]) .staggered-menu-panel,
.ss-staggered-nav:not([data-open]) .sm-prelayers {
    pointer-events: none;
}

.ss-staggered-nav .sm-panel-brand {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--ss-gold);
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.ss-staggered-nav .sm-panel-brand-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ss-gold);
    box-shadow: 0 0 10px rgba(251, 191, 36, 0.85);
    animation: ssOrbPulse 1.8s ease-in-out infinite;
}

.ss-staggered-nav .sm-panel-inner {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 0.72rem;
}

.ss-staggered-nav .sm-panel-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.52rem;
    counter-reset: smItem;
}

.ss-staggered-nav .sm-panel-itemWrap {
    position: relative;
    overflow: hidden;
    line-height: 1.05;
}

.ss-staggered-nav .sm-panel-item {
    position: relative;
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    padding: 0.32rem 2.2rem 0.32rem 0.80rem;
    border-radius: 12px;
    color: #f8fafc;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: clamp(1.22rem, 1.8vw, 1.62rem);
    cursor: pointer;
    line-height: 1.12;
    letter-spacing: -0.025em;
    text-transform: uppercase;
    transition: color 0.22s ease, transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1), background 0.22s ease;
    display: inline-block;
}

.ss-staggered-nav .sm-panel-item::before {
    content: "";
    position: absolute;
    left: 0;
    top: 18%;
    bottom: 18%;
    width: 3px;
    border-radius: 99px;
    background: linear-gradient(180deg, #fde68a, #f59e0b);
    transform: scaleY(0);
    transition: transform 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
}

.ss-staggered-nav .sm-panel-item:hover::before,
.ss-staggered-nav .sm-panel-item[data-active="true"]::before {
    transform: scaleY(1);
}

.ss-staggered-nav .sm-panel-itemLabel {
    display: inline-block;
    will-change: transform;
    transform-origin: 50% 100%;
}

.ss-staggered-nav .sm-panel-item:hover {
    color: var(--sm-accent, #fbbf24);
    background: rgba(139, 92, 246, 0.12);
    transform: translateX(4px);
}

.ss-staggered-nav .sm-panel-item[data-active="true"] {
    color: var(--sm-accent, #fbbf24);
    background: rgba(251, 191, 36, 0.08);
}

.ss-staggered-nav .sm-panel-item::after {
    counter-increment: smItem;
    content: counter(smItem, decimal-leading-zero);
    position: absolute;
    top: 0.48em;
    right: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--sm-accent, #fbbf24);
    letter-spacing: 0.05em;
    pointer-events: none;
    user-select: none;
    opacity: var(--sm-num-opacity, 1);
}

.ss-staggered-nav .sm-panel-sub {
    display: block;
    font-family: 'Outfit', sans-serif;
    font-size: 0.78rem;
    font-weight: 500;
    text-transform: none;
    letter-spacing: 0.01em;
    color: #a5b4fc;
    margin-top: 0.22rem;
}

.ss-staggered-nav .sm-socials {
    margin-top: 0.4rem;
    padding-top: 0.95rem;
    border-top: 1px solid rgba(251, 191, 36, 0.18);
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}

.ss-staggered-nav .sm-socials-title {
    margin: 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--sm-accent, #fbbf24);
}

.ss-staggered-nav .sm-socials-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
}

.ss-staggered-nav .sm-socials-link {
    font-size: 0.90rem;
    font-weight: 600;
    color: #e2e8f0;
    text-decoration: none;
    transition: color 0.25s ease, opacity 0.25s ease;
}

.ss-staggered-nav .sm-socials-link:hover {
    color: var(--sm-accent, #fbbf24);
}

/* Embedded Settings Controls inside Left StaggeredMenu Drawer */
.ss-staggered-nav .sm-settings-box {
    margin-top: 0.75rem;
    padding: 1.05rem 1.05rem 0.95rem 1.05rem;
    background: rgba(17, 13, 38, 0.72);
    border: 1px solid rgba(251, 191, 36, 0.24);
    border-radius: 16px;
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
}

.ss-staggered-nav .sm-settings-heading {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ss-gold);
    margin: 0;
}

.ss-staggered-nav .sm-setting-group {
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
}

.ss-staggered-nav .sm-setting-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    color: #e2e8f0;
    letter-spacing: 0.01em;
}

.ss-staggered-nav .sm-pill-list {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
}

.ss-staggered-nav .sm-pill-btn {
    background: rgba(24, 18, 52, 0.85);
    border: 1px solid rgba(167, 139, 250, 0.28);
    border-radius: 9px;
    padding: 0.32rem 0.62rem;
    color: #cbd5e1;
    font-family: 'Outfit', sans-serif;
    font-size: 0.74rem;
    font-weight: 600;
    cursor: pointer;
    text-align: left;
    transition: border-color 0.2s ease, background 0.2s ease, color 0.2s ease, transform 0.18s ease;
}

.ss-staggered-nav .sm-pill-btn:hover {
    border-color: rgba(251, 191, 36, 0.58);
    color: #fde68a;
    transform: translateY(-1px);
}

.ss-staggered-nav .sm-pill-btn[data-active="true"] {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.35), rgba(251, 191, 36, 0.18));
    border-color: rgba(251, 191, 36, 0.65);
    color: #fde68a;
}

.ss-staggered-nav .sm-switch-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    background: rgba(24, 18, 52, 0.72);
    border: 1px solid rgba(167, 139, 250, 0.20);
    border-radius: 10px;
    padding: 0.42rem 0.65rem;
    cursor: pointer;
    width: 100%;
    text-align: left;
    color: #e2e8f0;
    font-family: 'Outfit', sans-serif;
    font-size: 0.76rem;
    font-weight: 600;
    transition: border-color 0.2s ease;
}

.ss-staggered-nav .sm-switch-row:hover {
    border-color: rgba(251, 191, 36, 0.48);
}

.ss-staggered-nav .sm-switch-track {
    width: 32px;
    height: 18px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.28);
    position: relative;
    flex-shrink: 0;
    transition: background 0.2s ease;
}

.ss-staggered-nav .sm-switch-thumb {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: #f8fafc;
    position: absolute;
    top: 2px;
    left: 2px;
    transition: transform 0.2s cubic-bezier(0.34, 1.56, 0.64, 1), background 0.2s ease;
}

.ss-staggered-nav .sm-switch-row[data-on="true"] .sm-switch-track {
    background: rgba(251, 191, 36, 0.42);
}

.ss-staggered-nav .sm-switch-row[data-on="true"] .sm-switch-thumb {
    transform: translateX(14px);
    background: #fbbf24;
}

.ss-staggered-nav .sm-stepper-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    background: rgba(24, 18, 52, 0.72);
    border: 1px solid rgba(167, 139, 250, 0.20);
    border-radius: 10px;
    padding: 0.36rem 0.58rem;
}

.ss-staggered-nav .sm-stepper-title {
    font-size: 0.74rem;
    font-weight: 600;
    color: #e2e8f0;
}

.ss-staggered-nav .sm-stepper-controls {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}

.ss-staggered-nav .sm-step-btn {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    border: 1px solid rgba(251, 191, 36, 0.38);
    background: rgba(139, 92, 246, 0.22);
    color: #fde68a;
    font-weight: 700;
    cursor: pointer;
    line-height: 1;
}

.ss-staggered-nav .sm-step-btn:hover {
    background: rgba(251, 191, 36, 0.24);
}

.ss-staggered-nav .sm-step-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    color: #fde68a;
    min-width: 2.3rem;
    text-align: center;
}

.ss-staggered-nav .sm-action-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
}

.ss-staggered-nav .sm-action-btn {
    flex: 1 1 auto;
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.75), rgba(76, 29, 149, 0.85));
    border: 1px solid rgba(251, 191, 36, 0.42);
    border-radius: 9px;
    padding: 0.40rem 0.65rem;
    color: #fef3c7;
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    cursor: pointer;
    text-align: center;
}

.ss-staggered-nav .sm-action-btn:hover {
    border-color: rgba(251, 191, 36, 0.85);
}

@media (max-width: 768px) {
    .ss-staggered-nav .staggered-menu-header {
        left: 12px;
    }
    .ss-staggered-nav .staggered-menu-panel,
    .ss-staggered-nav .sm-prelayers {
        width: 100%;
    }
}
</style>
"""


def _inject_parent_script(script_id: str, script_body: str) -> None:
    """
    Execute script_body once directly inside window.parent.document.head's realm
    so listeners and animation loops survive Streamlit iframe replacements across reruns.
    """
    body_json = json.dumps(script_body)
    id_json = json.dumps(script_id)
    components.html(
        f"""
        <script>
          (function () {{
            const win = window.parent || window;
            const doc = win.document;
            if (!doc || !doc.head) return;
            const sid = {id_json};
            if (!doc.getElementById(sid)) {{
              const s = doc.createElement("script");
              s.id = sid;
              s.textContent = {body_json};
              doc.head.appendChild(s);
            }}
          }})();
        </script>
        """,
        height=0,
    )


def render_dark_veil(
    color: str = "#6b12ff",
    speed: float = 0.55,
    scale: float = 1.05,
    rotation: float = 0.0,
    flow: float = 1.05,
    warp: float = 0.10,
    variation: int = 2,
    brightness: float = 0.86,
    sheen: float = 0.38,
    glow: float = 0.48,
    grain: float = 0.03,
    quality: float = 0.5,
    mouse_interaction: bool = True,
    mouse_strength: float = 1.0,
    intro: bool = True,
    fade: float = 0.0,
    opacity: float = 0.90,
    light_mode: bool = False,
    paused: bool = False,
) -> None:
    """Mount or update the full-viewport WebGL2 React Bits <DarkVeil /> background in parent DOM."""
    engine_js = r"""
    (function () {
      if (window.__ssDarkVeilEngine) return;

      const doc = document;
      let root = doc.getElementById("ss-darkveil-root");
      if (!root) {
        root = doc.createElement("div");
        root.id = "ss-darkveil-root";
        root.className = "dark-veil-container";
        root.setAttribute("aria-hidden", "true");
        root.style.cssText = "position:fixed;top:0;left:0;right:0;bottom:0;width:100%;height:100%;z-index:0;pointer-events:none;overflow:hidden;background:#070514;";
        doc.body.insertBefore(root, doc.body.firstChild);
      }

      let canvas = root.querySelector("canvas.dark-veil-canvas");
      if (!canvas) {
        canvas = doc.createElement("canvas");
        canvas.className = "dark-veil-canvas";
        canvas.setAttribute("aria-hidden", "true");
        canvas.style.cssText = "position:absolute;inset:0;display:block;width:100%;height:100%;";
        root.appendChild(canvas);
      }

      const gl = canvas.getContext("webgl2", {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: "high-performance"
      });
      if (!gl) {
        window.__ssDarkVeilEngine = { update: function () {} };
        return;
      }

      const QUAD_VERTEX = `#version 300 es
in vec2 aPosition;
void main() {
  gl_Position = vec4(aPosition, 0.0, 1.0);
}`;

      const FIELD = `#version 300 es
precision highp float;
uniform vec2 uView;
uniform vec2 uScale;
uniform float uZoom;
uniform vec2 uTurn;
uniform float uTime;
uniform float uFlow;
uniform float uWarp;
uniform vec3 uSeed;
uniform vec4 uPointer;
uniform vec2 uDrag;
uniform float uUnfold;
uniform float uDither;
out vec4 outColor;

vec4 sigmoid(vec4 x) {
  return 1.0 / (1.0 + exp(-x));
}

vec4 cppn(vec2 coordinate, vec3 latent) {
  vec4 buf[8];
  buf[6]=vec4(coordinate.x,coordinate.y,latent.x,latent.y);
  buf[7]=vec4(latent.z,sqrt(coordinate.x*coordinate.x+coordinate.y*coordinate.y),0.,0.);
  buf[0]=mat4(vec4(6.5404263,-3.6126034,0.7590882,-1.13613),vec4(2.4582713,3.1660357,1.2219609,0.06276096),vec4(-5.478085,-6.159632,1.8701609,-4.7742867),vec4(6.039214,-5.542865,-0.90925294,3.251348))*buf[6]+mat4(vec4(0.8473259,-5.722911,3.975766,1.6522468),vec4(-0.24321538,0.5839259,-1.7661959,-5.350116),vec4(0.,0.,0.,0.),vec4(0.,0.,0.,0.))*buf[7]+vec4(0.21808943,1.1243913,-1.7969975,5.0294676);
  buf[1]=mat4(vec4(-3.3522482,-6.0612736,0.55641043,-4.4719114),vec4(0.8631464,1.7432913,5.643898,1.6106541),vec4(2.4941394,-3.5012043,1.7184316,6.357333),vec4(3.310376,8.209261,1.1355612,-1.165539))*buf[6]+mat4(vec4(5.24046,-13.034365,0.009859298,15.870829),vec4(2.987511,3.129433,-0.89023495,-1.6822904),vec4(0.,0.,0.,0.),vec4(0.,0.,0.,0.))*buf[7]+vec4(-5.9457836,-6.573602,-0.8812491,1.5436668);
  buf[0]=sigmoid(buf[0]);buf[1]=sigmoid(buf[1]);
  buf[2]=mat4(vec4(-15.219568,8.095543,-2.429353,-1.9381982),vec4(-5.951362,4.3115187,2.6393783,1.274315),vec4(-7.3145227,6.7297835,5.2473326,5.9411426),vec4(5.0796127,8.979051,-1.7278991,-1.158976))*buf[6]+mat4(vec4(-11.967154,-11.608155,6.1486754,11.237008),vec4(2.124141,-6.263192,-1.7050359,-0.7021966),vec4(0.,0.,0.,0.),vec4(0.,0.,0.,0.))*buf[7]+vec4(-4.17164,-3.2281182,-4.576417,-3.6401186);
  buf[3]=mat4(vec4(3.1832156,-13.738922,1.879223,3.233465),vec4(0.64300746,12.768129,1.9141049,0.50990224),vec4(-0.049295485,4.4807224,1.4733979,1.801449),vec4(5.0039253,13.000481,3.3991797,-4.5561905))*buf[6]+mat4(vec4(-0.1285731,7.720628,-3.1425676,4.742367),vec4(0.6393625,3.714393,-0.8108378,-0.39174938),vec4(0.,0.,0.,0.),vec4(0.,0.,0.,0.))*buf[7]+vec4(-1.1811101,-21.621881,0.7851888,1.2329718);
  buf[2]=sigmoid(buf[2]);buf[3]=sigmoid(buf[3]);
  buf[4]=mat4(vec4(5.214916,-7.183024,2.7228765,2.6592617),vec4(-5.601878,-25.3591,4.067988,0.4602802),vec4(-10.57759,24.286327,21.102104,37.546658),vec4(4.3024497,-1.9625226,2.3458803,-1.372816))*buf[0]+mat4(vec4(-17.6526,-10.507558,2.2587414,12.462782),vec4(6.265566,-502.75443,-12.642513,0.9112289),vec4(-10.983244,20.741234,-9.701768,-0.7635988),vec4(5.383626,1.4819539,-4.1911616,-4.8444734))*buf[1]+mat4(vec4(12.785233,-16.345072,-0.39901125,1.7955981),vec4(-30.48365,-1.8345358,1.4542528,-1.1118771),vec4(19.872723,-7.337935,-42.941723,-98.52709),vec4(8.337645,-2.7312303,-2.2927687,-36.142323))*buf[2]+mat4(vec4(-16.298317,3.5471997,-0.44300047,-9.444417),vec4(57.5077,-35.609753,16.163465,-4.1534753),vec4(-0.07470326,-3.8656476,-7.0901804,3.1523974),vec4(-12.559385,-7.077619,1.490437,-0.8211543))*buf[3]+vec4(-7.67914,15.927437,1.3207729,-1.6686112);
  buf[5]=mat4(vec4(-1.4109162,-0.372762,-3.770383,-21.367174),vec4(-6.2103205,-9.35908,0.92529047,8.82561),vec4(11.460242,-22.348068,13.625772,-18.693201),vec4(-0.3429052,-3.9905605,-2.4626114,-0.45033523))*buf[0]+mat4(vec4(7.3481627,-4.3661838,-6.3037653,-3.868115),vec4(1.5462853,6.5488915,1.9701879,-0.58291394),vec4(6.5858274,-2.2180402,3.7127688,-1.3730392),vec4(-5.7973905,10.134961,-2.3395722,-5.965605))*buf[1]+mat4(vec4(-2.5132585,-6.6685553,-1.4029363,-0.16285264),vec4(-0.37908727,0.53738135,4.389061,-1.3024765),vec4(-0.70647055,2.0111287,-5.1659346,-3.728635),vec4(-13.562562,10.487719,-0.9173751,-2.6487076))*buf[2]+mat4(vec4(-8.645013,6.5546675,-6.3944063,-5.5933375),vec4(-0.57783127,-1.077275,36.91025,5.736769),vec4(14.283112,3.7146652,7.1452246,-4.5958776),vec4(2.7192075,3.6021907,-4.366337,-2.3653464))*buf[3]+vec4(-5.9000807,-4.329569,1.2427121,8.59503);
  buf[4]=sigmoid(buf[4]);buf[5]=sigmoid(buf[5]);
  buf[6]=mat4(vec4(-1.61102,0.7970257,1.4675229,0.20917463),vec4(-28.793737,-7.1390953,1.5025433,4.656581),vec4(-10.94861,39.66238,0.74318546,-10.095605),vec4(-0.7229728,-1.5483948,0.7301322,2.1687684))*buf[0]+mat4(vec4(3.2547753,21.489103,-1.0194173,-3.3100595),vec4(-3.7316632,-3.3792162,-7.223193,-0.23685838),vec4(13.1804495,0.7916005,5.338587,5.687114),vec4(-4.167605,-17.798311,-6.815736,-1.6451967))*buf[1]+mat4(vec4(0.604885,-7.800309,-7.213122,-2.741014),vec4(-3.522382,-0.12359311,-0.5258442,0.43852118),vec4(9.6752825,-22.853785,2.062431,0.099892326),vec4(-4.3196306,-17.730087,2.5184598,5.30267))*buf[2]+mat4(vec4(-6.545563,-15.790176,-6.0438633,-5.415399),vec4(-43.591583,28.551912,-16.00161,18.84728),vec4(4.212382,8.394307,3.0958717,8.657522),vec4(-5.0237565,-4.450633,-4.4768,-5.5010443))*buf[3]+mat4(vec4(1.6985557,-67.05806,6.897715,1.9004834),vec4(1.8680354,2.3915145,2.5231109,4.081538),vec4(11.158006,1.7294737,2.0738268,7.386411),vec4(-4.256034,-306.24686,8.258898,-17.132736))*buf[4]+mat4(vec4(1.6889864,-4.5852966,3.8534803,-6.3482175),vec4(1.3543309,-1.2640043,9.932754,2.9079645),vec4(-5.2770967,0.07150358,-0.13962056,3.3269649),vec4(28.34703,-4.918278,6.1044083,4.085355))*buf[5]+vec4(6.6818056,12.522166,-3.7075126,-4.104386);
  buf[7]=mat4(vec4(-8.265602,-4.7027016,5.098234,0.7509808),vec4(8.6507845,-17.15949,16.51939,-8.884479),vec4(-4.036479,-2.3946867,-2.6055532,-1.9866527),vec4(-2.2167742,-1.8135649,-5.9759874,4.8846445))*buf[0]+mat4(vec4(6.7790847,3.5076547,-2.8191125,-2.7028968),vec4(-5.743024,-0.27844876,1.4958696,-5.0517144),vec4(13.122226,15.735168,-2.9397483,-4.101023),vec4(-14.375265,-5.030483,-6.2599335,2.9848232))*buf[1]+mat4(vec4(4.0950394,-0.94011575,-5.674733,4.755022),vec4(4.3809423,4.8310084,1.7425908,-3.437416),vec4(2.117492,0.16342592,-104.56341,16.949184),vec4(-5.22543,-2.994248,3.8350096,-1.9364246))*buf[2]+mat4(vec4(-5.900337,1.7946124,-13.604192,-3.8060522),vec4(6.6583457,31.911177,25.164474,91.81147),vec4(11.840538,4.1503043,-0.7314397,6.768467),vec4(-6.3967767,4.034772,6.1714606,-0.32874924))*buf[3]+mat4(vec4(3.4992442,-196.91893,-8.923708,2.8142626),vec4(3.4806502,-3.1846354,5.1725626,5.1804223),vec4(-2.4009497,15.585794,1.2863957,2.0252278),vec4(-71.25271,-62.441242,-8.138444,0.50670296))*buf[4]+mat4(vec4(-12.291733,-11.176166,-7.3474145,4.390294),vec4(10.805477,5.6337385,-0.9385842,-4.7348723),vec4(-12.869276,-7.039391,5.3029537,7.5436664),vec4(1.4593618,8.91898,3.5101583,5.840625))*buf[5]+vec4(2.2415268,-6.705987,-0.98861027,-2.117676);
  buf[6]=sigmoid(buf[6]);buf[7]=sigmoid(buf[7]);
  buf[0]=mat4(vec4(1.6794263,1.3817469,2.9625452,0.),vec4(-1.8834411,-1.4806935,-3.5924516,0.),vec4(-1.3279216,-1.0918057,-2.3124623,0.),vec4(0.2662234,0.23235129,0.44178495,0.))*buf[0]+mat4(vec4(-0.6299101,-0.5945583,-0.9125601,0.),vec4(0.17828953,0.18300213,0.18182953,0.),vec4(-2.96544,-2.5819945,-4.9001055,0.),vec4(1.4195864,1.1868085,2.5176322,0.))*buf[1]+mat4(vec4(-1.2584374,-1.0552157,-2.1688404,0.),vec4(-0.7200217,-0.52666044,-1.438251,0.),vec4(0.15345335,0.15196142,0.272854,0.),vec4(0.945728,0.8861938,1.2766753,0.))*buf[2]+mat4(vec4(-2.4218085,-1.968602,-4.35166,0.),vec4(-22.683098,-18.0544,-41.954372,0.),vec4(0.63792,0.5470648,1.1078634,0.),vec4(-1.5489894,-1.3075932,-2.6444845,0.))*buf[3]+mat4(vec4(-0.49252132,-0.39877754,-0.91366625,0.),vec4(0.95609266,0.7923952,1.640221,0.),vec4(0.30616966,0.15693925,0.8639857,0.),vec4(1.1825981,0.94504964,2.176963,0.))*buf[4]+mat4(vec4(0.35446745,0.3293795,0.59547555,0.),vec4(-0.58784515,-0.48177817,-1.0614829,0.),vec4(2.5271258,1.9991658,4.6846647,0.),vec4(0.13042648,0.08864098,0.30187556,0.))*buf[5]+mat4(vec4(-1.7718065,-1.4033192,-3.3355875,0.),vec4(3.1664357,2.638297,5.378702,0.),vec4(-3.1724713,-2.6107926,-5.549295,0.),vec4(-2.851368,-2.249092,-5.3013067,0.))*buf[6]+mat4(vec4(1.5203838,1.2212278,2.8404984,0.),vec4(1.5210563,1.2651345,2.683903,0.),vec4(2.9789467,2.4364579,5.2347264,0.),vec4(2.2270417,1.8825914,3.8028636,0.))*buf[7]+vec4(-1.5468478,-3.6171484,0.24762098,0.);
  buf[0]=sigmoid(buf[0]);
  return vec4(buf[0].x,buf[0].y,buf[0].z,1.);
}

float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

mat2 rotate(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat2(c, s, -s, c);
}

void main() {
  vec2 css = gl_FragCoord.xy * uScale;
  vec2 uv = (css * 2.0 - uView) / uView.y;
  uv.y = -uv.y;
  vec2 anchor = vec2(uView.x / uView.y, -1.0);

  vec2 pointer = vec2(uPointer.x * 2.0 - uView.x, uPointer.y * 2.0 - uView.y) / uView.y;
  vec2 offset = uv - pointer;
  float touch = uPointer.z * exp(-dot(offset, offset) / (uPointer.w * uPointer.w));
  uv = pointer + rotate(touch * 0.6) * offset;
  uv -= uDrag * touch;

  float t = uTime;
  uv = rotate(0.06 * uFlow * sin(t * 0.17)) * uv;
  uv += 0.05 * uFlow * vec2(sin(t * 0.21), cos(t * 0.13));
  uv = anchor + mat2(uTurn.x, uTurn.y, -uTurn.y, uTurn.x) * uv * 2.0 / uZoom;
  uv += uWarp * vec2(sin(uv.y * 6.283 + t * 0.5), cos(uv.x * 6.283 + t * 0.5)) * 0.05;

  vec3 latent = uSeed + 0.1 * uFlow * vec3(sin(0.3 * t), sin(0.69 * t), sin(0.44 * t));
  latent += touch * vec3(0.12, -0.1, 0.16);
  latent.z += uUnfold;

  vec3 veil = cppn(uv, latent).rgb;
  veil += (hash(gl_FragCoord.xy) - 0.5) * uDither;
  outColor = vec4(veil, 1.0);
}`;

      const COMPOSITE = `#version 300 es
precision highp float;
uniform sampler2D uField;
uniform vec2 uResolution;
uniform vec2 uTexel;
uniform vec3 uColor;
uniform vec3 uInk;
uniform float uGain;
uniform float uSheen;
uniform float uGlow;
uniform float uPresence;
uniform float uGrain;
uniform float uFade;
uniform float uOpacity;
uniform float uTime;
uniform float uLightMode;
uniform vec4 uLight;
out vec4 outColor;

float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float smootherstep(float edge, float x) {
  float t = clamp(x / max(edge, 0.0001), 0.0, 1.0);
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float level(vec2 uv, float lod) {
  return textureLod(uField, uv, lod).b;
}

void main() {
  vec2 uv = gl_FragCoord.xy / uResolution;
  float base = clamp(level(uv, 0.0), 0.0, 1.0);
  float glow = 0.0;
  glow += level(uv, 2.0) * 0.4;
  glow += level(uv, 3.0) * 0.3;
  glow += level(uv, 4.0) * 0.2;
  glow += level(uv, 5.0) * 0.1;

  float dx = level(uv + vec2(uTexel.x, 0.0), 0.0) - level(uv - vec2(uTexel.x, 0.0), 0.0);
  float dy = level(uv + vec2(0.0, uTexel.y), 0.0) - level(uv - vec2(0.0, uTexel.y), 0.0);
  vec2 slope = vec2(dx / (2.0 * uTexel.x) * (uResolution.y / uResolution.x), dy / (2.0 * uTexel.y));
  vec3 normal = normalize(vec3(-slope * 0.12, 1.0));
  vec2 pixel = gl_FragCoord.xy / uResolution.y;
  vec3 toLight = normalize(vec3(uLight.xy - pixel, 0.7));
  vec3 halfway = normalize(toLight + vec3(0.0, 0.0, 1.0));
  float facing = max(dot(normal, halfway), 0.0);
  float sheen = pow(facing, 40.0) * smoothstep(0.08, 0.7, base);
  float near = uLight.z * exp(-dot(uLight.xy - pixel, uLight.xy - pixel) / 0.2);

  float energy = pow(base, 2.2) * uGain * (1.0 + near * 0.4);
  energy += pow(glow, 2.2) * uGlow * uGain;
  energy *= uPresence;
  vec3 light = uColor * energy;
  light += uColor * energy * energy * 0.35;
  vec3 gleam = mix(uColor * 2.0, vec3(1.0), 0.55);
  light += gleam * sheen * uSheen * (0.8 + near * 0.4) * uPresence;

  float edge = uFade * 0.5;
  float mask = smootherstep(edge, uv.x) * smootherstep(edge, 1.0 - uv.x) * smootherstep(edge, uv.y) * smootherstep(edge, 1.0 - uv.y);
  mask *= uOpacity;
  float grain = (hash(gl_FragCoord.xy + fract(uTime * 7.31) * 113.0) - 0.5) * uGrain;
  float dither = (hash(gl_FragCoord.yx + 31.7) - 0.5) / 255.0;

  float peak = max(light.r, max(light.g, light.b));
  if (uLightMode > 0.5) {
    float cover = 1.0 - exp(-peak * 1.6);
    vec3 ink = mix(uInk, uInk * 0.82, smoothstep(0.5, 1.0, cover));
    ink = mix(ink, vec3(1.0), clamp(sheen * uSheen * 1.5, 0.0, 1.0) * 0.8);
    float alpha = clamp(cover * 0.85 * (1.0 + grain) + dither, 0.0, 1.0) * mask;
    outColor = vec4(ink * alpha, alpha);
  } else {
    vec3 color = 1.0 - exp(-light);
    color = pow(color, vec3(1.0 / 2.2));
    color = clamp(color + grain * peak + dither, 0.0, 1.0) * mask;
    outColor = vec4(color, max(color.r, max(color.g, color.b)));
  }
}`;

      const INTRO_SECONDS = 1.8;
      const MAX_FIELD_PIXELS = 900000;
      const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

      const variationOffsets = variation => {
        const n = Number(variation) || 0;
        if (!n) return [0, 0, 0];
        const wave = k => {
          const v = Math.sin(n * 12.9898 + k * 78.233) * 43758.5453;
          return v - Math.floor(v) - 0.5;
        };
        return [wave(1), wave(2), wave(3)];
      };

      const compile = (type, source) => {
        const shader = gl.createShader(type);
        if (!shader) return null;
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (gl.getShaderParameter(shader, gl.COMPILE_STATUS)) return shader;
        gl.deleteShader(shader);
        return null;
      };

      const link = fragmentSource => {
        const vertex = compile(gl.VERTEX_SHADER, QUAD_VERTEX);
        const fragment = compile(gl.FRAGMENT_SHADER, fragmentSource);
        const program = gl.createProgram();
        if (!vertex || !fragment || !program) return null;
        gl.attachShader(program, vertex);
        gl.attachShader(program, fragment);
        gl.bindAttribLocation(program, 0, "aPosition");
        gl.linkProgram(program);
        gl.deleteShader(vertex);
        gl.deleteShader(fragment);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
          gl.deleteProgram(program);
          return null;
        }
        const uniforms = {};
        const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
        for (let i = 0; i < count; i++) {
          const info = gl.getActiveUniform(program, i);
          if (info) uniforms[info.name] = gl.getUniformLocation(program, info.name);
        }
        return { program, uniforms };
      };

      const floatTargets = !!gl.getExtension("EXT_color_buffer_float");
      const fieldProgram = link(FIELD);
      const compositeProgram = link(COMPOSITE);
      if (!fieldProgram || !compositeProgram) {
        window.__ssDarkVeilEngine = { update: function () {} };
        return;
      }

      const buffer = gl.createBuffer();
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const texture = gl.createTexture();
      const framebuffer = gl.createFramebuffer();
      const target = { width: 0, height: 0 };
      const sizeTarget = (width, height) => {
        if (target.width === width && target.height === height) return;
        target.width = width;
        target.height = height;
        gl.bindTexture(gl.TEXTURE_2D, texture);
        const levels = Math.floor(Math.log2(Math.max(width, height))) + 1;
        gl.texStorage2D(gl.TEXTURE_2D, levels, floatTargets ? gl.RGBA16F : gl.RGBA8, width, height);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      };

      const probe = doc.createElement("canvas").getContext("2d", { willReadFrequently: true });
      const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const colorCache = new Map();
      const toLinear = value => {
        if (colorCache.has(value)) return colorCache.get(value);
        let rgb = [1, 1, 1];
        if (probe) {
          probe.clearRect(0, 0, 1, 1);
          probe.fillStyle = "#ffffff";
          probe.fillStyle = value;
          probe.fillRect(0, 0, 1, 1);
          const data = probe.getImageData(0, 0, 1, 1).data;
          rgb = [data[0], data[1], data[2]].map(v => Math.pow(v / 255, 2.2));
        }
        colorCache.set(value, rgb);
        return rgb;
      };

      let s = {
        color: "#6b12ff", speed: 0.5, scale: 1.05, rotation: 0, flow: 1.05, warp: 0.1,
        variation: 2, brightness: 0.86, sheen: 0.38, glow: 0.48, grain: 0.03,
        quality: 0.5, mouseInteraction: true, mouseStrength: 1.0, intro: true,
        fade: 0, opacity: 0.90, lightMode: false, paused: false
      };
      const view = { width: 1, height: 1, fieldWidth: 1, fieldHeight: 1 };
      const pointer = { x: 0, y: 0, inside: false };
      const state = {
        clock: 0,
        intro: 0,
        touch: 0,
        x: 0,
        y: 0,
        dragX: 0,
        dragY: 0,
        lightX: 0.5,
        lightY: 0.15
      };
      let raf = 0;
      let last = 0;

      const render = () => {
        const presence = state.intro * state.intro * state.intro * (state.intro * (state.intro * 6 - 15) + 10);
        gl.bindVertexArray(vao);
        sizeTarget(view.fieldWidth, view.fieldHeight);

        const f = fieldProgram.uniforms;
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.viewport(0, 0, target.width, target.height);
        gl.useProgram(fieldProgram.program);
        const angle = (s.rotation * Math.PI) / 180;
        const [sx, sy, sz] = variationOffsets(s.variation);
        gl.uniform2f(f.uView, view.width, view.height);
        gl.uniform2f(f.uScale, view.width / target.width, view.height / target.height);
        gl.uniform1f(f.uZoom, s.scale);
        gl.uniform2f(f.uTurn, Math.cos(angle), Math.sin(angle));
        gl.uniform1f(f.uTime, state.clock);
        gl.uniform1f(f.uFlow, s.flow);
        gl.uniform1f(f.uWarp, s.warp);
        gl.uniform3f(f.uSeed, 0.3948333106474662 + sx, 0.36 + sy, 0.14 + sz);
        gl.uniform4f(f.uPointer, state.x, state.y, state.touch * s.mouseStrength * 0.9, 0.42);
        gl.uniform2f(f.uDrag, (state.dragX * 2) / view.height, (state.dragY * 2) / view.height);
        gl.uniform1f(f.uUnfold, (1 - presence) * 0.45);
        gl.uniform1f(f.uDither, floatTargets ? 0 : 1 / 255);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.generateMipmap(gl.TEXTURE_2D);

        const c = compositeProgram.uniforms;
        const tint = toLinear(s.color);
        const tone = 0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2];
        const depth = Math.min(1, 0.2 / Math.max(tone, 0.001));
        const ink = tint.map(v => Math.pow(Math.min(1, v * depth), 1 / 2.2));
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.useProgram(compositeProgram.program);
        gl.uniform2f(c.uResolution, canvas.width, canvas.height);
        gl.uniform2f(c.uTexel, 1 / target.width, 1 / target.height);
        gl.uniform3fv(c.uColor, tint);
        gl.uniform3fv(c.uInk, ink);
        gl.uniform1f(c.uGain, 1.15 * s.brightness);
        gl.uniform1f(c.uSheen, 0.5 * s.sheen);
        gl.uniform1f(c.uGlow, s.glow);
        gl.uniform1f(c.uPresence, presence);
        gl.uniform1f(c.uGrain, s.grain);
        gl.uniform1f(c.uFade, s.fade);
        gl.uniform1f(c.uOpacity, s.opacity);
        gl.uniform1f(c.uTime, state.clock % 1000);
        gl.uniform1f(c.uLightMode, s.lightMode ? 1 : 0);
        gl.uniform4f(
          c.uLight,
          (state.lightX * view.width) / view.height,
          1 - state.lightY,
          state.touch * s.mouseStrength,
          0
        );
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform1i(c.uField, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };

      const frame = now => {
        raf = 0;
        if (doc.hidden) return;
        const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
        last = now;
        const moving = !s.paused && !reduce;
        if (moving) state.clock += dt * s.speed;
        if (!s.intro || reduce) state.intro = 1;
        else if (state.intro < 1) state.intro = Math.min(1, state.intro + dt / INTRO_SECONDS);

        const engaged = s.mouseInteraction && pointer.inside && !reduce;
        if (engaged && state.touch < 0.01) {
          state.x = pointer.x;
          state.y = pointer.y;
        }
        const follow = 1 - Math.exp(-dt * 9);
        const prevX = state.x;
        const prevY = state.y;
        state.x += (pointer.x - state.x) * follow;
        state.y += (pointer.y - state.y) * follow;
        const velX = (state.x - prevX) / Math.max(dt, 0.001);
        const velY = (state.y - prevY) / Math.max(dt, 0.001);
        const dragBlend = 1 - Math.exp(-dt * 5);
        state.dragX += (clamp(velX * 0.12, -120, 120) - state.dragX) * dragBlend;
        state.dragY += (clamp(-velY * 0.12, -120, 120) - state.dragY) * dragBlend;
        state.touch += ((engaged ? 1 : 0) - state.touch) * (1 - Math.exp(-dt * (engaged ? 3 : 1.6)));
        const lightGoalX = engaged ? pointer.x / view.width : 0.5;
        const lightGoalY = engaged ? pointer.y / view.height : 0.15;
        const lightFollow = 1 - Math.exp(-dt * 4);
        state.lightX += (lightGoalX - state.lightX) * lightFollow;
        state.lightY += (lightGoalY - state.lightY) * lightFollow;
        render();

        const settling =
          state.intro < 1 ||
          Math.abs((engaged ? 1 : 0) - state.touch) > 0.002 ||
          Math.abs(state.dragX) + Math.abs(state.dragY) > 0.05 ||
          Math.abs(pointer.x - state.x) + Math.abs(pointer.y - state.y) > 0.3 ||
          Math.abs(lightGoalX - state.lightX) + Math.abs(lightGoalY - state.lightY) > 0.0005;
        if (moving || settling) raf = requestAnimationFrame(frame);
        else last = 0;
      };

      const wake = () => {
        if (!raf && !doc.hidden) raf = requestAnimationFrame(frame);
      };

      const resize = () => {
        const rect = root.getBoundingClientRect();
        const width = Math.max(1, Math.round(rect.width || window.innerWidth || doc.documentElement.clientWidth || 1280));
        const height = Math.max(1, Math.round(rect.height || window.innerHeight || doc.documentElement.clientHeight || 800));
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        view.width = width;
        view.height = height;
        canvas.width = Math.max(1, Math.round(width * ratio));
        canvas.height = Math.max(1, Math.round(height * ratio));
        let fieldScale = s.quality;
        if (width * height * fieldScale * fieldScale > MAX_FIELD_PIXELS) {
          fieldScale = Math.sqrt(MAX_FIELD_PIXELS / (width * height));
        }
        view.fieldWidth = Math.max(1, Math.round(width * fieldScale));
        view.fieldHeight = Math.max(1, Math.round(height * fieldScale));
        render();
        wake();
      };

      if (window.ResizeObserver) {
        const ro = new ResizeObserver(resize);
        ro.observe(root);
        ro.observe(doc.documentElement);
      }
      window.addEventListener("resize", resize, { passive: true });
      window.addEventListener("pointermove", event => {
        const rect = root.getBoundingClientRect();
        pointer.x = event.clientX - rect.left;
        pointer.y = event.clientY - rect.top;
        pointer.inside = pointer.x >= 0 && pointer.y >= 0 && pointer.x <= rect.width && pointer.y <= rect.height;
        wake();
      }, { passive: true });
      doc.documentElement.addEventListener("pointerleave", () => {
        pointer.inside = false;
        wake();
      });
      doc.addEventListener("visibilitychange", () => {
        last = 0;
        wake();
      });

      window.__ssDarkVeilEngine = {
        update: function (cfg) {
          const prevQ = s.quality;
          s = Object.assign({}, cfg);
          if (!s.intro || reduce) state.intro = 1;
          root.style.cssText = "position:fixed;top:0;left:0;right:0;bottom:0;width:100%;height:100%;z-index:0;pointer-events:none;overflow:hidden;background:#070514;";
          canvas.style.cssText = "position:absolute;inset:0;display:block;width:100%;height:100%;";
          if (s.quality !== prevQ || view.width !== (window.innerWidth || view.width) || view.height !== (window.innerHeight || view.height)) {
            resize();
          } else {
            render();
            wake();
          }
        }
      };

      if (window.__ssDarkVeilPending) {
        window.__ssDarkVeilEngine.update(window.__ssDarkVeilPending);
      } else {
        resize();
      }
    })();
    """
    _inject_parent_script("ss-darkveil-engine-js", engine_js)

    cfg = {
        "color": str(color),
        "speed": float(speed),
        "scale": max(0.1, float(scale)),
        "rotation": float(rotation),
        "flow": max(0.0, float(flow)),
        "warp": max(0.0, float(warp)),
        "variation": float(variation),
        "brightness": max(0.0, float(brightness)),
        "sheen": max(0.0, float(sheen)),
        "glow": max(0.0, float(glow)),
        "grain": max(0.0, float(grain)),
        "quality": max(0.25, min(1.0, float(quality))),
        "mouseInteraction": bool(mouse_interaction),
        "mouseStrength": max(0.0, float(mouse_strength)),
        "intro": bool(intro),
        "fade": max(0.0, min(1.0, float(fade))),
        "opacity": max(0.0, min(1.0, float(opacity))),
        "lightMode": bool(light_mode),
        "paused": bool(paused),
    }
    cfg_json = json.dumps(cfg)
    components.html(
        f"""
        <script>
          (function () {{
            const win = window.parent || window;
            const cfg = {cfg_json};
            win.__ssDarkVeilPending = cfg;
            if (win.__ssDarkVeilEngine) win.__ssDarkVeilEngine.update(cfg);
          }})();
        </script>
        """,
        height=0,
    )


def render_spotlight_tracker() -> None:
    """Attach spotlight glow, subtle 3D tilt, ambient drifting motes, and KPI CountUp animations."""
    spotlight_js = r"""
    (function () {
      if (window.__ssSpotlightAttachedV3) return;
      window.__ssSpotlightAttachedV3 = true;

      // Ambient drifting golden & lavender motes over DarkVeil
      if (!document.getElementById("ss-ambient-motes")) {
        const motesWrap = document.createElement("div");
        motesWrap.id = "ss-ambient-motes";
        motesWrap.setAttribute("aria-hidden", "true");
        for (let i = 0; i < 18; i++) {
          const m = document.createElement("span");
          m.className = "ss-mote";
          const sz = (2 + (i % 4) * 1.4).toFixed(1);
          const gold = i % 3 !== 0;
          m.style.width = sz + "px";
          m.style.height = sz + "px";
          m.style.left = ((i * 5.7 + 3) % 96).toFixed(1) + "%";
          m.style.background = gold ? "rgba(253, 230, 138, 0.72)" : "rgba(192, 132, 252, 0.65)";
          m.style.boxShadow = gold ? "0 0 10px rgba(251, 191, 36, 0.6)" : "0 0 10px rgba(168, 85, 247, 0.5)";
          m.style.setProperty("--dur", (11 + (i % 7) * 2.3).toFixed(1) + "s");
          m.style.setProperty("--delay", (-1 * (i * 1.4)).toFixed(1) + "s");
          m.style.setProperty("--drift-x", ((i % 2 === 0 ? 1 : -1) * (12 + (i % 5) * 8)) + "px");
          motesWrap.appendChild(m);
        }
        document.body.appendChild(motesWrap);
      }

      document.addEventListener("mousemove", function (e) {
        const cards = document.querySelectorAll(".ss-card, .ss-hero, [data-testid='stMetric']");
        for (let i = 0; i < cards.length; i++) {
          const rect = cards[i].getBoundingClientRect();
          const rx = (e.clientX - rect.left) / Math.max(rect.width, 1);
          const ry = (e.clientY - rect.top) / Math.max(rect.height, 1);
          cards[i].style.setProperty("--spot-x", (rx * 100).toFixed(1) + "%");
          cards[i].style.setProperty("--spot-y", (ry * 100).toFixed(1) + "%");

          if (cards[i].classList.contains("ss-hero") || cards[i].classList.contains("ss-card")) {
            const inside = rx >= 0 && rx <= 1 && ry >= 0 && ry <= 1;
            const tiltX = inside ? ((0.5 - ry) * 2.2).toFixed(2) + "deg" : "0deg";
            const tiltY = inside ? ((rx - 0.5) * 2.2).toFixed(2) + "deg" : "0deg";
            cards[i].style.setProperty("--tilt-x", tiltX);
            cards[i].style.setProperty("--tilt-y", tiltY);
          }
        }
      }, { passive: true });

      // React Bits / anime.js style CountUp for pure numeric telemetry values
      const runCountUps = () => {
        const vals = document.querySelectorAll("[data-testid='stMetricValue'] div, .ss-meta-val");
        vals.forEach(el => {
          if (el.getAttribute("data-ss-counted")) return;
          const raw = (el.textContent || "").trim();
          const match = raw.match(/^([\d,]+)$/);
          if (!match) return;
          const target = parseInt(raw.replace(/,/g, ""), 10);
          if (!Number.isFinite(target) || target <= 0) return;
          el.setAttribute("data-ss-counted", "1");
          const dur = 620;
          const t0 = performance.now();
          const step = now => {
            const p = Math.min(1, (now - t0) / dur);
            const eased = 1 - Math.pow(1 - p, 3);
            const cur = Math.round(target * eased);
            el.textContent = cur.toLocaleString();
            if (p < 1) requestAnimationFrame(step);
            else el.textContent = raw;
          };
          requestAnimationFrame(step);
        });
      };

      const countObs = new MutationObserver(runCountUps);
      countObs.observe(document.body, { childList: true, subtree: true });
      runCountUps();
    })();
    """
    _inject_parent_script("ss-spotlight-v3-js", spotlight_js)


def render_staggered_menu(
    active_portal: str,
    active_workspace: str,
    admin_enabled: bool = True,
    accent_color: str = "#fbbf24",
    settings_config: dict | None = None,
) -> None:
    """
    Mount/sync the unified React Bits <StaggeredMenu position="left" /> drawer
    (containing navigation AND all active portal/camera/vocabulary settings) in parent DOM.
    """
    menu_engine_js = r"""
    (function () {
      if (window.__ssStaggeredMenuEngineLeftV6) return;

      const doc = document;
      const win = window;

      const clickSidebarMatch = (selector, matchText) => {
        if (!matchText) return false;
        const sidebar = doc.querySelector('[data-testid="stSidebar"]');
        if (!sidebar) return false;
        const els = Array.from(sidebar.querySelectorAll(selector));
        for (let i = 0; i < els.length; i++) {
          const txt = (els[i].innerText || els[i].textContent || "").trim();
          if (txt.includes(matchText)) {
            els[i].click();
            return true;
          }
        }
        return false;
      };

      const clickSidebarToggle = matchText => {
        if (!matchText) return false;
        const sidebar = doc.querySelector('[data-testid="stSidebar"]');
        if (!sidebar) return false;
        const blocks = Array.from(sidebar.querySelectorAll('[data-testid="stCheckbox"]'));
        for (let i = 0; i < blocks.length; i++) {
          const txt = (blocks[i].innerText || blocks[i].textContent || "").trim();
          if (!txt.includes(matchText)) continue;
          const inp = blocks[i].querySelector('input[type="checkbox"]');
          if (inp) {
            inp.click();
            return true;
          }
          const lbl = blocks[i].querySelector("label");
          if (lbl) {
            lbl.click();
            return true;
          }
        }
        return clickSidebarMatch("label", matchText);
      };

      const flushPendingNav = () => {
        const pending = win.__ssPendingNav;
        if (!pending) return;
        if (pending.portal && clickSidebarMatch("label", pending.portal)) {
          pending.portal = null;
        }
        if (!pending.portal && pending.workspace && clickSidebarMatch("label", pending.workspace)) {
          win.__ssPendingNav = null;
        } else if (!pending.portal && !pending.workspace) {
          win.__ssPendingNav = null;
        }
      };

      const ensureGsap = cb => {
        if (win.gsap) {
          cb(win.gsap);
          return;
        }
        let script = doc.getElementById("ss-gsap-cdn");
        if (!script) {
          script = doc.createElement("script");
          script.id = "ss-gsap-cdn";
          script.src = "https://cdn.jsdelivr.net/npm/gsap@3.12.7/dist/gsap.min.js";
          script.async = true;
          script.onload = () => cb(win.gsap || null);
          script.onerror = () => cb(null);
          doc.head.appendChild(script);
        } else {
          script.addEventListener("load", () => cb(win.gsap || null), { once: true });
          script.addEventListener("error", () => cb(null), { once: true });
        }
      };

      const renderSettingsBox = (box, settings) => {
        if (!settings || (!settings.groups?.length && !settings.toggles?.length && !settings.sliders?.length && !settings.actions?.length)) {
          box.style.display = "none";
          box.innerHTML = "";
          return;
        }
        box.style.display = "flex";
        box.innerHTML = "";

        const heading = doc.createElement("div");
        heading.className = "sm-settings-heading";
        heading.textContent = settings.title || "Settings & Controls";
        box.appendChild(heading);

        if (settings.subtitle) {
          const sub = doc.createElement("div");
          sub.style.cssText = "font-size:0.74rem;color:#cbd5e1;margin-top:-0.35rem;";
          sub.textContent = settings.subtitle;
          box.appendChild(sub);
        }

        (settings.groups || []).forEach(grp => {
          const wrap = doc.createElement("div");
          wrap.className = "sm-setting-group";
          const lbl = doc.createElement("div");
          lbl.className = "sm-setting-label";
          lbl.textContent = grp.label;
          wrap.appendChild(lbl);

          const list = doc.createElement("div");
          list.className = "sm-pill-list";
          (grp.options || []).forEach(opt => {
            const b = doc.createElement("button");
            b.type = "button";
            b.className = "sm-pill-btn";
            b.textContent = opt.display || opt.match;
            if (opt.active) b.setAttribute("data-active", "true");
            b.addEventListener("click", () => {
              clickSidebarMatch("label", opt.match);
            });
            list.appendChild(b);
          });
          wrap.appendChild(list);
          box.appendChild(wrap);
        });

        (settings.toggles || []).forEach(tog => {
          const btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "sm-switch-row";
          btn.setAttribute("data-on", tog.value ? "true" : "false");
          const txt = doc.createElement("span");
          txt.textContent = tog.label;
          const track = doc.createElement("span");
          track.className = "sm-switch-track";
          const thumb = doc.createElement("span");
          thumb.className = "sm-switch-thumb";
          track.appendChild(thumb);
          btn.appendChild(txt);
          btn.appendChild(track);
          btn.addEventListener("click", () => {
            clickSidebarToggle(tog.match || tog.label);
          });
          box.appendChild(btn);
        });

        (settings.sliders || []).forEach(sl => {
          const row = doc.createElement("div");
          row.className = "sm-stepper-row";
          const title = doc.createElement("span");
          title.className = "sm-stepper-title";
          title.textContent = sl.label;

          const ctrls = doc.createElement("div");
          ctrls.className = "sm-stepper-controls";
          const dec = doc.createElement("button");
          dec.type = "button";
          dec.className = "sm-step-btn";
          dec.textContent = "-";
          dec.addEventListener("click", () => clickSidebarMatch("button", sl.decMatch));

          const val = doc.createElement("span");
          val.className = "sm-step-val";
          val.textContent = String(sl.value);

          const inc = doc.createElement("button");
          inc.type = "button";
          inc.className = "sm-step-btn";
          inc.textContent = "+";
          inc.addEventListener("click", () => clickSidebarMatch("button", sl.incMatch));

          ctrls.appendChild(dec);
          ctrls.appendChild(val);
          ctrls.appendChild(inc);
          row.appendChild(title);
          row.appendChild(ctrls);
          box.appendChild(row);
        });

        if (settings.actions && settings.actions.length) {
          const row = doc.createElement("div");
          row.className = "sm-action-row";
          settings.actions.forEach(act => {
            const ab = doc.createElement("button");
            ab.type = "button";
            ab.className = "sm-action-btn";
            ab.textContent = act.label;
            ab.addEventListener("click", () => {
              clickSidebarMatch("button", act.match || act.label);
            });
            row.appendChild(ab);
          });
          box.appendChild(row);
        }
      };

      const buildShell = payload => {
        const existing = doc.getElementById("ss-staggered-nav");
        if (existing && existing.getAttribute("data-position") === "left" && existing.getAttribute("data-sm-ver") === "v6") {
          return existing;
        }
        if (existing) existing.remove();

        const wrapper = doc.createElement("div");
        wrapper.id = "ss-staggered-nav";
        wrapper.className = "ss-staggered-nav staggered-menu-wrapper";
        wrapper.setAttribute("data-position", "left");
        wrapper.setAttribute("data-sm-ver", "v6");
        wrapper.style.setProperty("--sm-accent", payload.accentColor || "#fbbf24");

        const prelayers = doc.createElement("div");
        prelayers.className = "sm-prelayers";
        prelayers.setAttribute("aria-hidden", "true");
        payload.colors.forEach(c => {
          const layer = doc.createElement("div");
          layer.className = "sm-prelayer";
          layer.style.background = c;
          prelayers.appendChild(layer);
        });

        const header = doc.createElement("header");
        header.className = "staggered-menu-header";
        header.setAttribute("aria-label", "SignSetu menu toggle");

        const toggleBtn = doc.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "sm-toggle";
        toggleBtn.setAttribute("aria-label", "Open menu");
        toggleBtn.setAttribute("aria-expanded", "false");
        toggleBtn.setAttribute("aria-controls", "ss-staggered-panel");

        const textWrap = doc.createElement("span");
        textWrap.className = "sm-toggle-textWrap";
        textWrap.setAttribute("aria-hidden", "true");
        const textInner = doc.createElement("span");
        textInner.className = "sm-toggle-textInner";
        textInner.innerHTML = '<span class="sm-toggle-line">Menu</span><span class="sm-toggle-line">Close</span>';
        textWrap.appendChild(textInner);

        const icon = doc.createElement("span");
        icon.className = "sm-icon";
        icon.setAttribute("aria-hidden", "true");
        const lineH = doc.createElement("span");
        lineH.className = "sm-icon-line";
        const lineV = doc.createElement("span");
        lineV.className = "sm-icon-line sm-icon-line-v";
        icon.appendChild(lineH);
        icon.appendChild(lineV);

        toggleBtn.appendChild(textWrap);
        toggleBtn.appendChild(icon);
        header.appendChild(toggleBtn);

        const panel = doc.createElement("aside");
        panel.id = "ss-staggered-panel";
        panel.className = "staggered-menu-panel";
        panel.setAttribute("aria-hidden", "true");

        const inner = doc.createElement("div");
        inner.className = "sm-panel-inner";

        const brand = doc.createElement("div");
        brand.className = "sm-panel-brand";
        brand.innerHTML = '<span class="sm-panel-brand-dot"></span><span>SignSetu Navigation</span>';

        const list = doc.createElement("ul");
        list.className = "sm-panel-list";
        list.setAttribute("role", "list");
        list.setAttribute("data-numbering", "true");

        payload.items.forEach((it, idx) => {
          const li = doc.createElement("li");
          li.className = "sm-panel-itemWrap";
          const btn = doc.createElement("button");
          btn.type = "button";
          btn.className = "sm-panel-item";
          btn.setAttribute("data-index", String(idx + 1));
          btn.setAttribute("data-portal", it.portal || "");
          if (it.workspace) btn.setAttribute("data-workspace", it.workspace);

          const lbl = doc.createElement("span");
          lbl.className = "sm-panel-itemLabel";
          lbl.textContent = it.label;

          const sub = doc.createElement("span");
          sub.className = "sm-panel-sub";
          sub.textContent = it.sub;

          btn.appendChild(lbl);
          btn.appendChild(sub);
          li.appendChild(btn);
          list.appendChild(li);
        });

        const settingsBox = doc.createElement("div");
        settingsBox.id = "ss-menu-settings-box";
        settingsBox.className = "sm-settings-box";

        const socials = doc.createElement("div");
        socials.className = "sm-socials";
        socials.innerHTML = `
          <h3 class="sm-socials-title">Project</h3>
          <ul class="sm-socials-list" role="list">
            <li class="sm-socials-item">
              <a class="sm-socials-link" href="https://github.com/TejassJoshii/EDI-SignSetu" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
            </li>
            <li class="sm-socials-item">
              <span class="sm-socials-link" style="opacity:0.78;cursor:default;">ISLVT + CSLRT + 61-Class</span>
            </li>
          </ul>
        `;

        inner.appendChild(brand);
        inner.appendChild(list);
        inner.appendChild(settingsBox);
        inner.appendChild(socials);
        panel.appendChild(inner);

        wrapper.appendChild(prelayers);
        wrapper.appendChild(header);
        wrapper.appendChild(panel);
        doc.body.appendChild(wrapper);

        const preLayerEls = Array.from(prelayers.querySelectorAll(".sm-prelayer"));
        panel.style.transform = "translateX(-100%)";
        preLayerEls.forEach(el => (el.style.transform = "translateX(-100%)"));
        lineV.style.transform = "translate(-50%, -50%) rotate(90deg)";

        let isOpen = false;
        let gsapRef = null;

        const setOpen = nextOpen => {
          isOpen = nextOpen;
          toggleBtn.setAttribute("aria-expanded", String(isOpen));
          toggleBtn.setAttribute("aria-label", isOpen ? "Close menu" : "Open menu");
          panel.setAttribute("aria-hidden", String(!isOpen));
          if (isOpen) wrapper.setAttribute("data-open", "true");
          else wrapper.removeAttribute("data-open");

          const g = gsapRef;
          if (!g) {
            panel.style.transition = "transform 0.44s cubic-bezier(0.22, 1, 0.36, 1)";
            panel.style.transform = isOpen ? "translateX(0%)" : "translateX(-100%)";
            preLayerEls.forEach((el, i) => {
              el.style.transition = `transform ${0.34 + i * 0.06}s cubic-bezier(0.22, 1, 0.36, 1)`;
              el.style.transform = isOpen ? "translateX(0%)" : "translateX(-100%)";
            });
            icon.style.transition = "transform 0.45s cubic-bezier(0.22, 1, 0.36, 1)";
            icon.style.transform = isOpen ? "rotate(225deg)" : "rotate(0deg)";
            textInner.style.transition = "transform 0.38s cubic-bezier(0.22, 1, 0.36, 1)";
            textInner.style.transform = isOpen ? "translateY(-50%)" : "translateY(0%)";
            return;
          }

          const itemEls = Array.from(panel.querySelectorAll(".sm-panel-itemLabel"));
          const subEls = Array.from(panel.querySelectorAll(".sm-panel-sub"));
          const itemBtns = Array.from(panel.querySelectorAll(".sm-panel-item"));
          const socialTitle = panel.querySelector(".sm-socials-title");
          const socialLinks = Array.from(panel.querySelectorAll(".sm-socials-link"));

          if (isOpen) {
            const seq = ["Menu", "Close", "Menu", "Close"];
            textInner.innerHTML = seq.map(t => `<span class="sm-toggle-line">${t}</span>`).join("");
            g.set(textInner, { yPercent: 0 });
            g.to(textInner, { yPercent: -75, duration: 0.65, ease: "power4.out" });
            g.to(icon, { rotate: 225, duration: 0.75, ease: "power4.out", overwrite: "auto" });

            g.set(itemEls, { yPercent: 140, rotate: 10 });
            g.set(subEls, { y: 12, opacity: 0 });
            g.set(itemBtns, { "--sm-num-opacity": 0 });
            g.set(settingsBox, { y: 16, opacity: 0 });
            if (socialTitle) g.set(socialTitle, { opacity: 0 });
            if (socialLinks.length) g.set(socialLinks, { y: 24, opacity: 0 });

            const tl = g.timeline();
            preLayerEls.forEach((el, i) => {
              tl.fromTo(el, { xPercent: -100, x: 0 }, { xPercent: 0, x: 0, duration: 0.48, ease: "power4.out" }, i * 0.07);
            });
            const panelAt = preLayerEls.length * 0.07 + 0.06;
            tl.fromTo(panel, { xPercent: -100, x: 0 }, { xPercent: 0, x: 0, duration: 0.64, ease: "power4.out" }, panelAt);
            tl.to(itemEls, {
              yPercent: 0,
              rotate: 0,
              duration: 0.88,
              ease: "power4.out",
              stagger: { each: 0.09, from: "start" }
            }, panelAt + 0.12);
            tl.to(subEls, {
              y: 0,
              opacity: 1,
              duration: 0.62,
              ease: "power3.out",
              stagger: { each: 0.09, from: "start" }
            }, panelAt + 0.18);
            tl.to(itemBtns, {
              "--sm-num-opacity": 1,
              duration: 0.55,
              ease: "power2.out",
              stagger: { each: 0.08, from: "start" }
            }, panelAt + 0.22);
            tl.to(settingsBox, { y: 0, opacity: 1, duration: 0.52, ease: "power3.out" }, panelAt + 0.26);
            if (socialTitle) tl.to(socialTitle, { opacity: 1, duration: 0.42, ease: "power2.out" }, panelAt + 0.30);
            if (socialLinks.length) {
              tl.to(socialLinks, {
                y: 0,
                opacity: 1,
                duration: 0.48,
                ease: "power3.out",
                stagger: { each: 0.07, from: "start" }
              }, panelAt + 0.34);
            }
          } else {
            const seq = ["Close", "Menu", "Close", "Menu"];
            textInner.innerHTML = seq.map(t => `<span class="sm-toggle-line">${t}</span>`).join("");
            g.set(textInner, { yPercent: 0 });
            g.to(textInner, { yPercent: -75, duration: 0.52, ease: "power4.out" });
            g.to(icon, { rotate: 0, duration: 0.35, ease: "power3.inOut", overwrite: "auto" });
            g.to([...preLayerEls, panel], {
              xPercent: -100,
              x: 0,
              duration: 0.34,
              ease: "power3.in",
              overwrite: "auto"
            });
          }
        };

        toggleBtn.addEventListener("click", ev => {
          ev.stopPropagation();
          setOpen(!isOpen);
        });

        doc.addEventListener("mousedown", ev => {
          if (!isOpen) return;
          if (!panel.contains(ev.target) && !toggleBtn.contains(ev.target)) {
            setOpen(false);
          }
        });

        list.addEventListener("click", ev => {
          const btn = ev.target.closest(".sm-panel-item");
          if (!btn) return;
          const targetPortal = btn.getAttribute("data-portal") || "";
          const targetWorkspace = btn.getAttribute("data-workspace") || "";
          setOpen(false);

          win.__ssPendingNav = {
            portal: targetPortal || null,
            workspace: targetWorkspace || null
          };
          flushPendingNav();
          setTimeout(flushPendingNav, 180);
          setTimeout(flushPendingNav, 420);
        });

        ensureGsap(g => {
          gsapRef = g;
          if (g) {
            g.set([panel, ...preLayerEls], { clearProps: "transform" });
            g.set([panel, ...preLayerEls], { xPercent: -100, x: 0, opacity: 1 });
            g.set(lineH, { transformOrigin: "50% 50%", rotate: 0 });
            g.set(lineV, { transformOrigin: "50% 50%", rotate: 90 });
            g.set(icon, { transformOrigin: "50% 50%", rotate: 0 });
          }
        });

        const obs = new MutationObserver(() => flushPendingNav());
        obs.observe(doc.body, { childList: true, subtree: true });
        return wrapper;
      };

      window.__ssStaggeredMenuEngineLeftV6 = {
        update: function (payload) {
          const wrapper = buildShell(payload);
          wrapper.style.setProperty("--sm-accent", payload.accentColor || "#fbbf24");
          const btns = wrapper.querySelectorAll(".sm-panel-item[data-portal]");
          btns.forEach(btn => {
            const p = btn.getAttribute("data-portal");
            const w = btn.getAttribute("data-workspace") || "";
            if (!p) return;
            const active =
              (payload.activePortal.includes(p)) &&
              (!w || payload.activeWorkspace.includes(w.slice(0, 10)));
            if (active) btn.setAttribute("data-active", "true");
            else btn.removeAttribute("data-active");
          });
          const settingsBox = doc.getElementById("ss-menu-settings-box");
          if (settingsBox) renderSettingsBox(settingsBox, payload.settings || null);
          flushPendingNav();
        }
      };

      if (window.__ssMenuPending) {
        window.__ssStaggeredMenuEngineLeftV6.update(window.__ssMenuPending);
      }
    })();
    """
    _inject_parent_script("ss-staggered-menu-left-v6-js", menu_engine_js)

    items = [
        {
            "label": "ISL Translator",
            "sub": "Live camera & uploaded sentence sign translation",
            "portal": "User Translator",
            "workspace": "ISL Sentence Translator",
        },
        {
            "label": "Quick Signs",
            "sub": "Fast digit recognition 0-10 via webcam or video",
            "portal": "User Translator",
            "workspace": "Quick Signs (0–10)",
        },
    ]
    if admin_enabled:
        items.append(
            {
                "label": "Admin Studio",
                "sub": "Locked dataset manager, training monitor & evaluation",
                "portal": "Admin Studio",
                "workspace": "",
            }
        )

    state_payload = json.dumps(
        {
            "items": items,
            "activePortal": active_portal,
            "activeWorkspace": active_workspace,
            "accentColor": accent_color,
            "colors": ["#fde68a", "#a855f7", "#4c1d95"],
            "settings": settings_config,
        }
    )
    components.html(
        f"""
        <script>
          (function () {{
            const win = window.parent || window;
            const p = {state_payload};
            win.__ssMenuPending = p;
            if (win.__ssStaggeredMenuEngineLeftV6) win.__ssStaggeredMenuEngineLeftV6.update(p);
          }})();
        </script>
        """,
        height=0,
    )
