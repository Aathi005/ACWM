"""Visual theme for the ACWM dashboard (obsidian black, stale grain texture,
yellow headings).

Streamlit's default look is intentionally plain.  This module injects a single
small stylesheet so the dashboard reads as one product: yellow-highlighted
headings, card-style metrics, a tinted sidebar and consistent tabs/buttons.

The theme is presentation only.  It never changes data, labels or scientific
warnings, and it is applied exactly once from ``dashboard.main``.

Python 3.9.6: no PEP 604 unions, no lowercase builtin generics.
"""

from __future__ import annotations

import streamlit as st

__all__ = ["ACCENT", "HIGHLIGHT", "CSS", "inject_theme"]

#: Primary accent colour used by the CSS and the charts.
ACCENT = "#22D3EE"

#: Yellow used behind every heading.
HIGHLIGHT = "#FACC15"

#: Large fixed watermark: an eight-node ring echoing the eight ACWM stages,
#: with an ACWM monogram at its centre.
_RING_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "width='640' height='640' viewBox='0 0 640 640'%3E"
    "%3Cg fill='none' stroke='%23D5DAE1' stroke-opacity='0.075' "
    "stroke-width='2.5'%3E"
    "%3Ccircle cx='320' cy='320' r='214'/%3E"
    "%3Ccircle cx='320' cy='320' r='146' stroke-dasharray='5 15' "
    "stroke-opacity='0.055'/%3E"
    "%3Cpath d='M320 320L320 106M320 320L471 168M320 320L534 320"
    "M320 320L471 472M320 320L320 534M320 320L169 472M320 320L106 320"
    "M320 320L169 168' stroke-opacity='0.04'/%3E"
    "%3Ccircle cx='320' cy='106' r='15'/%3E"
    "%3Ccircle cx='471' cy='168' r='15'/%3E"
    "%3Ccircle cx='534' cy='320' r='15'/%3E"
    "%3Ccircle cx='471' cy='472' r='15'/%3E"
    "%3Ccircle cx='320' cy='534' r='15'/%3E"
    "%3Ccircle cx='169' cy='472' r='15'/%3E"
    "%3Ccircle cx='106' cy='320' r='15'/%3E"
    "%3Ccircle cx='169' cy='168' r='15'/%3E"
    "%3Ccircle cx='320' cy='320' r='46' stroke-opacity='0.065'/%3E"
    "%3Cpath d='M306 320h28M320 306v28' stroke='%23C8CDD5' "
    "stroke-opacity='0.11'/%3E"
    "%3C/g%3E"
    "%3Ctext x='320' y='338' text-anchor='middle' "
    "font-family='Segoe UI, Arial, sans-serif' font-size='46' "
    "font-weight='700' fill='%23D5DAE1' fill-opacity='0.09'>ACWM%3C/text%3E"
    "%3C/svg%3E"
)

#: Animated blurred-bubble watermarks: five soft bubbles split across two
#: layers so the groups drift and revolve independently behind the content.
_BUBBLES_A_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "width='1200' height='1200' viewBox='0 0 1200 1200'%3E"
    "%3Ccircle cx='230' cy='280' r='150' fill='%23D5DAE1' fill-opacity='0.40'/%3E"
    "%3Ccircle cx='980' cy='230' r='115' fill='%23C8CDD5' fill-opacity='0.34'/%3E"
    "%3Ccircle cx='640' cy='690' r='95' fill='%23B4B9C1' fill-opacity='0.30'/%3E"
    "%3C/svg%3E"
)

_BUBBLES_B_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "width='1200' height='1200' viewBox='0 0 1200 1200'%3E"
    "%3Ccircle cx='1010' cy='900' r='165' fill='%23C2C7CF' fill-opacity='0.34'/%3E"
    "%3Ccircle cx='200' cy='980' r='130' fill='%23D6DBE2' fill-opacity='0.34'/%3E"
    "%3C/svg%3E"
)

#: Tiling "stale" texture for the black page background: faint mottled
#: patches, dust specks and hairline scratches.  Low opacity keeps text
#: readable while giving the page an aged, concrete-like grain.
_STALE_TEXTURE_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "width='420' height='420' viewBox='0 0 420 420'%3E"
    "%3Cdefs%3E"
    "%3CradialGradient id='acwm-stale-glow'%3E"
    "%3Cstop offset='0' stop-color='%23D0D3D8' stop-opacity='0.11'/%3E"
    "%3Cstop offset='0.55' stop-color='%239D9FA6' stop-opacity='0.05'/%3E"
    "%3Cstop offset='1' stop-color='%239D9FA6' stop-opacity='0'/%3E"
    "%3C/radialGradient%3E"
    "%3C/defs%3E"
    "%3Ccircle cx='112' cy='112' r='100' fill='url(%23acwm-stale-glow)'/%3E"
    "%3Ccircle cx='304' cy='144' r='108' fill='url(%23acwm-stale-glow)'/%3E"
    "%3Ccircle cx='164' cy='310' r='98' fill='url(%23acwm-stale-glow)'/%3E"
    "%3Ccircle cx='328' cy='330' r='86' fill='url(%23acwm-stale-glow)'/%3E"
    "%3Ccircle cx='78' cy='232' r='74' fill='url(%23acwm-stale-glow)'/%3E"
    "%3Cg fill='%23E2E6ED'%3E"
    "%3Ccircle cx='18' cy='26' r='0.9' fill-opacity='0.20'/%3E"
    "%3Ccircle cx='77' cy='91' r='0.8' fill-opacity='0.16'/%3E"
    "%3Ccircle cx='112' cy='38' r='1.1' fill-opacity='0.15'/%3E"
    "%3Ccircle cx='168' cy='74' r='0.9' fill-opacity='0.18'/%3E"
    "%3Ccircle cx='214' cy='18' r='1.3' fill-opacity='0.13'/%3E"
    "%3Ccircle cx='262' cy='102' r='0.8' fill-opacity='0.20'/%3E"
    "%3Ccircle cx='318' cy='52' r='1.0' fill-opacity='0.15'/%3E"
    "%3Ccircle cx='372' cy='132' r='1.2' fill-opacity='0.13'/%3E"
    "%3Ccircle cx='404' cy='36' r='0.9' fill-opacity='0.18'/%3E"
    "%3Ccircle cx='46' cy='158' r='1.0' fill-opacity='0.17'/%3E"
    "%3Ccircle cx='96' cy='204' r='0.8' fill-opacity='0.20'/%3E"
    "%3Ccircle cx='142' cy='168' r='1.1' fill-opacity='0.13'/%3E"
    "%3Ccircle cx='198' cy='230' r='0.9' fill-opacity='0.17'/%3E"
    "%3Ccircle cx='254' cy='188' r='0.8' fill-opacity='0.20'/%3E"
    "%3Ccircle cx='302' cy='246' r='1.2' fill-opacity='0.13'/%3E"
    "%3Ccircle cx='358' cy='212' r='0.9' fill-opacity='0.18'/%3E"
    "%3Ccircle cx='398' cy='284' r='1.0' fill-opacity='0.15'/%3E"
    "%3Ccircle cx='28' cy='276' r='1.1' fill-opacity='0.15'/%3E"
    "%3Ccircle cx='84' cy='322' r='0.9' fill-opacity='0.18'/%3E"
    "%3Ccircle cx='138' cy='288' r='0.8' fill-opacity='0.17'/%3E"
    "%3Ccircle cx='184' cy='354' r='1.2' fill-opacity='0.13'/%3E"
    "%3Ccircle cx='238' cy='312' r='0.9' fill-opacity='0.18'/%3E"
    "%3Ccircle cx='294' cy='376' r='0.8' fill-opacity='0.20'/%3E"
    "%3Ccircle cx='346' cy='336' r='1.0' fill-opacity='0.15'/%3E"
    "%3Ccircle cx='392' cy='392' r='1.1' fill-opacity='0.17'/%3E"
    "%3Ccircle cx='58' cy='404' r='0.9' fill-opacity='0.13'/%3E"
    "%3Ccircle cx='160' cy='410' r='1.3' fill-opacity='0.12'/%3E"
    "%3Ccircle cx='286' cy='148' r='1.8' fill-opacity='0.11'/%3E"
    "%3Ccircle cx='120' cy='122' r='1.5' fill-opacity='0.12'/%3E"
    "%3C/g%3E"
    "%3Cg fill='none' stroke='%23DCE1E8' stroke-opacity='0.09' "
    "stroke-width='0.6'%3E"
    "%3Cpath d='M12 62l34 -9M120 14l18 26M248 92l42 -6M332 38l26 16"
    "M76 184l30 -10M188 212l26 8M302 246l44 -12M34 318l28 14"
    "M156 336l38 -12M262 372l36 8M382 336l22 18'/%3E"
    "%3Cpath d='M0 210q60 -18 120 0t120 4t180 -8' stroke-opacity='0.06'/%3E"
    "%3Cpath d='M90 420q22 -70 8 -130t20 -120' stroke-opacity='0.06'/%3E"
    "%3C/g%3E"
    "%3C/svg%3E"
)

#: One stylesheet for the whole app.  Selectors use Streamlit's stable
#: ``data-testid`` attributes so a minor Streamlit upgrade degrades gracefully
#: instead of breaking the layout.
CSS = ("""
:root {
    --acwm-bg: #040405;
    --acwm-surface: #0E0F12;
    --acwm-surface-2: #16171C;
    --acwm-line: #26282F;
    --acwm-ink: #E8E9EE;
    --acwm-body: #C8CBD3;
    --acwm-muted: #8C919D;
    --acwm-accent: #22D3EE;
    --acwm-accent-dark: #06B6D4;
    --acwm-accent-soft: rgba(34, 211, 238, 0.14);
    --acwm-highlight: #FACC15;
    --acwm-highlight-ink: #08080A;
    --acwm-stale-texture: url("__STALE_TEXTURE_SVG__");
}

/* ── Page frame ─────────────────────────────────────────────── */
html {
    scroll-behavior: smooth;
}
.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}
/* Butter-smooth page switch: Streamlit mounts fresh element containers
   for the incoming page, so each fades and glides into place. */
@keyframes acwm-page-enter {
    from {
        opacity: 0;
        transform: translate3d(0, 14px, 0) scale(0.994);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}
.block-container [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {
    animation: acwm-page-enter 0.5s cubic-bezier(0.22, 1, 0.36, 1);
}
[data-testid="stAppViewContainer"] {
    position: relative;
    isolation: isolate;
    background-color: #040405;
    background-image:
        var(--acwm-stale-texture),
        repeating-linear-gradient(112deg, rgba(255, 255, 255, 0.018) 0 1px, transparent 1px 9px),
        radial-gradient(circle at 82% 4%, rgba(255, 255, 255, 0.032), transparent 42%),
        radial-gradient(circle at 8% 96%, rgba(255, 255, 255, 0.026), transparent 38%),
        radial-gradient(ellipse at 50% 0%, rgba(200, 202, 207, 0.03), transparent 60%),
        url("__RING_SVG__"),
        radial-gradient(circle at 50% 50%, transparent 55%, rgba(0, 0, 0, 0.72) 100%);
    background-repeat: repeat, repeat, no-repeat, no-repeat, no-repeat,
        no-repeat, no-repeat;
    background-position: 0 0, 0 0, center, center, center,
        right -120px bottom -150px, center;
    background-size: 420px 420px, auto, auto, auto, auto,
        760px 760px, auto;
    background-attachment: fixed, fixed, fixed, fixed, fixed,
        fixed, fixed;
}

/* Five blurred bubbles drifting/revolving behind the content like a
   gentle screensaver watermark.  Painted above the page background and
   below all dashboard content; reduced-motion users get a still glow. */
[data-testid="stAppViewContainer"]::before,
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    inset: -20vmax;
    z-index: -1;
    pointer-events: none;
    background-repeat: no-repeat;
    background-position: center;
    background-size: contain;
    opacity: 0.30;
    filter: blur(26px) saturate(0);
    will-change: transform;
}
[data-testid="stAppViewContainer"]::before 
    background-image: url("__BUBBLES_A_SVG__");
    animation: acwm-bubble-drift-a 54s linear infinite;
}
[data-testid="stAppViewContainer"]::after {
    background-image: url("__BUBBLES_B_SVG__");
    opacity: 0.26;
    animation: acwm-bubble-drift-b 74s linear infinite;
}
@keyframes acwm-bubble-drift-a {
    0% { transform: translate3d(-2vmax, 1.2vmax, 0) rotate(0deg) scale(1); }
    50% { transform: translate3d(2vmax, -1.4vmax, 0) rotate(180deg) scale(1.06); }
    100% { transform: translate3d(-2vmax, 1.2vmax, 0) rotate(360deg) scale(1); }
}
@keyframes acwm-bubble-drift-b {
    0% { transform: translate3d(2vmax, -1vmax, 0) rotate(360deg) scale(1.04); }
    50% { transform: translate3d(-2vmax, 1.3vmax, 0) rotate(180deg) scale(1); }
    100% { transform: translate3d(2vmax, -1vmax, 0) rotate(0deg) scale(1.04); }
}
@media (prefers-reduced-motion: reduce) {
    html {
        scroll-behavior: auto;
    }
    [data-testid="stAppViewContainer"]::before,
    [data-testid="stAppViewContainer"]::after {
        animation: none;
    }
    .block-container [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {
        animation: none;
    }
}
[data-testid="stHeader"] {
    background: transparent;
}
/* Hide Streamlit's own chrome so the dashboard reads as a standalone app. */
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
#MainMenu {
    display: none !important;
    visibility: hidden !important;
}
footer { visibility: hidden; }
hr {
    margin: 1.5rem 0;
    border-color: var(--acwm-line);
}

/* ── Headings: restrained research-dashboard typography ─────── */
.block-container h1,
.block-container h2,
.block-container h3 {
    display: block;
    max-width: 100%;
    background: transparent;
    color: var(--acwm-ink) !important;
    border-radius: 0;
    box-shadow: none;
    filter: none;
    line-height: 1.25;
    letter-spacing: -0.01em;
}
.block-container h1 {
    font-size: 1.85rem !important;
    font-weight: 700;
    padding: 0 0 0.55rem;
    margin-bottom: 0.55rem;
    border-bottom: 1px solid var(--acwm-line);
}
.block-container h2 {
    font-size: 1.16rem !important;
    font-weight: 650;
    padding: 0 0 0 0.65rem;
    margin-top: 1.65rem;
    margin-bottom: 0.65rem;
    border-left: 2px solid var(--acwm-accent);
}
.block-container h3 {
    font-size: 0.98rem !important;
    font-weight: 650;
    padding: 0 0 0 0.55rem;
    margin-top: 1.35rem;
    margin-bottom: 0.5rem;
    border-left: 2px solid var(--acwm-line);
}
.block-container h4 {
    color: var(--acwm-accent);
    font-weight: 650;
}
strong {
    color: #F8FAFC;
    text-shadow: 0 0 12px rgba(250, 204, 21, 0.16);
}
.markdown-body mark,
.block-container mark {
    background: rgba(250, 204, 21, 0.24);
    color: #F8FAFC;
    border-radius: 4px;
    padding: 0 0.18rem;
    box-shadow: 0 0 14px rgba(250, 204, 21, 0.30);
}

/* ── Sidebar ────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #050506;
    background-image:
        var(--acwm-stale-texture),
        linear-gradient(180deg, #050506 0%, #0B0C0E 100%);
    background-repeat: repeat, no-repeat;
    background-size: 420px 420px, auto;
    border-right: 1px solid var(--acwm-line);
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    background: transparent;
    color: var(--acwm-accent) !important;
    box-shadow: none;
    border: none;
    padding: 0;
    letter-spacing: 0.02em;
}
[data-testid="stSidebar"] p {
    color: var(--acwm-body);
}
[data-testid="stSidebarNav"] a {
    border-radius: 10px;
    padding: 0.18rem 0.45rem;
    color: var(--acwm-muted);
    opacity: 0.68;
    filter: blur(1.2px);
    transform: translateZ(0);
    transition:
        filter 0.3s ease,
        opacity 0.3s ease,
        background 0.25s ease,
        color 0.25s ease,
        box-shadow 0.25s ease,
        transform 0.25s ease;
}
[data-testid="stSidebarNav"] a:hover {
    background: var(--acwm-accent-soft);
    color: var(--acwm-accent);
    opacity: 0.95;
    filter: blur(0.35px);
}
/* Only the current page stays crisp; every other menu item is blurred. */
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(
        90deg,
        rgba(34, 211, 238, 0.20),
        rgba(34, 211, 238, 0.04)
    );
    color: var(--acwm-ink);
    font-weight: 700;
    opacity: 1;
    filter: blur(0px);
    transform: translateX(3px);
    box-shadow:
        inset 2px 0 0 var(--acwm-accent),
        0 0 18px rgba(34, 211, 238, 0.18);
    text-shadow: 0 0 10px rgba(34, 211, 238, 0.25);
}
[data-testid="stSidebarNav"] a[aria-current="page"]:hover {
    background: linear-gradient(
        90deg,
        rgba(34, 211, 238, 0.24),
        rgba(34, 211, 238, 0.06)
    );
    color: var(--acwm-ink);
    opacity: 1;
    filter: blur(0px);
}

/* ── Metric cards ───────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
}
[data-testid="stMetricLabel"] p {
    font-size: clamp(0.66rem, 0.92vw, 0.76rem) !important;
    font-weight: 600;
    letter-spacing: 0.01em;
    text-transform: none;
    color: var(--acwm-muted) !important;
}
[data-testid="stMetricValue"] {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: clamp(1.15rem, 1.8vw, 1.6rem) !important;
}
@media (max-width: 1100px) {
    [data-testid="stMetric"] {
        padding: 0.65rem 0.55rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 0.95rem !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.58rem !important;
        letter-spacing: 0.03em;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
}

/* ── Tabs ───────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--acwm-line);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 0.45rem 0.95rem;
    font-weight: 600;
    color: var(--acwm-body);
}
.stTabs [aria-selected="true"] {
    color: var(--acwm-accent) !important;
    background: var(--acwm-accent-soft);
}

/* ── Buttons and links ──────────────────────────────────────── */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid var(--acwm-line);
    background: var(--acwm-surface);
    color: var(--acwm-ink);
}
.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
    background: var(--acwm-accent);
    border-color: var(--acwm-accent);
    color: #06202A;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover {
    background: var(--acwm-accent-dark);
    border-color: var(--acwm-accent-dark);
    color: #06202A;
}
[data-testid="stPageLink"] a {
    border: 1px solid var(--acwm-line);
    border-radius: 10px;
    padding: 0.35rem 0.7rem;
    background: var(--acwm-surface);
    color: var(--acwm-ink);
    font-weight: 600;
    text-decoration: none;
}
[data-testid="stPageLink"] a:hover {
    border-color: var(--acwm-accent);
    background: var(--acwm-accent-soft);
    color: var(--acwm-accent);
}
.block-container a {
    color: var(--acwm-accent);
}

/* ── Surfaces: expanders, alerts, tables, code ──────────────── */
[data-testid="stExpander"] {
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-radius: 12px;
}
[data-testid="stExpander"] summary {
    color: var(--acwm-ink);
}
[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid var(--acwm-line);
}
[data-testid="stDataFrame"] {
    border: 1px solid var(--acwm-line);
    border-radius: 12px;
    overflow: hidden;
}
code {
    background: #121316;
    color: #FBBF24;
    border-radius: 5px;
}
[data-testid="stCaptionContainer"] p {
    color: var(--acwm-muted);
}

/* ── ACWM stage cards ("How ACWM works") ────────────────────── */
.acwm-stages {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.85rem;
    margin-top: 0.35rem;
}
@media (max-width: 820px) {
    .acwm-stages {
        grid-template-columns: 1fr;
    }
}
.acwm-stage-card {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    padding: 0.85rem 0.95rem 0.9rem;
    background: linear-gradient(160deg, rgba(22, 23, 27, 0.96), rgba(12, 13, 16, 0.96));
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 14px;
    transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.acwm-stage-card:hover {
    border-color: var(--acwm-accent);
    border-left-color: var(--acwm-highlight);
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
}
.acwm-stage-head {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}
.acwm-stage-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 2rem;
    height: 1.55rem;
    padding: 0 0.4rem;
    border-radius: 7px;
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.26);
    color: var(--acwm-accent);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.74rem;
    font-weight: 650;
    letter-spacing: 0.04em;
}
.acwm-stage-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.96rem;
}
.acwm-stage-desc {
    color: var(--acwm-body);
    font-size: 0.85rem;
    line-height: 1.45;
}
.acwm-stage-formula {
    align-self: flex-start;
    margin-top: 0.1rem;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.25);
    color: var(--acwm-accent);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.74rem;
    white-space: normal;
}

/* ── Overview telemetry grid ────────────────────────────────── */
.acwm-telemetry {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.35rem 0 0.6rem;
}
@media (max-width: 900px) {
    .acwm-telemetry {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@media (max-width: 560px) {
    .acwm-telemetry {
        grid-template-columns: 1fr;
    }
}
.acwm-telemetry-card {
    padding: 0.8rem 0.95rem 0.85rem;
    background: linear-gradient(165deg, rgba(22, 23, 27, 0.94), rgba(12, 13, 16, 0.94));
    border: 1px solid var(--acwm-line);
    border-left: 2px solid rgba(34, 211, 238, 0.5);
    border-radius: 12px;
}
.acwm-telemetry-label {
    color: var(--acwm-muted);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.acwm-telemetry-value {
    margin-top: 0.28rem;
    color: var(--acwm-ink);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.92rem;
    font-weight: 650;
    line-height: 1.35;
    overflow-wrap: anywhere;
}
.acwm-telemetry-meta {
    margin-top: 0.22rem;
    color: var(--acwm-muted);
    font-size: 0.72rem;
    line-height: 1.4;
    overflow-wrap: anywhere;
}

/* ── Ask page: composer, answer card, chips ─────────────────── */
.acwm-method-hint {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    margin: 0.35rem 0 0.5rem;
    padding: 0.65rem 0.85rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-highlight);
    border-radius: 12px;
}
.acwm-method-hint-icon {
    font-size: 1.15rem;
    line-height: 1.35;
}
.acwm-method-hint-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.88rem;
    margin-bottom: 0.1rem;
}
.acwm-method-hint-desc {
    color: var(--acwm-muted);
    font-size: 0.78rem;
    line-height: 1.4;
}
.acwm-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.4rem 0 0.35rem;
}
.acwm-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background: rgba(190, 192, 198, 0.10);
    border: 1px solid var(--acwm-line);
    color: var(--acwm-body);
    font-size: 0.76rem;
    font-weight: 600;
    line-height: 1.35;
    white-space: normal;
}
.acwm-chip-method {
    background: rgba(34, 211, 238, 0.14);
    border-color: rgba(34, 211, 238, 0.42);
    color: var(--acwm-accent);
}
.acwm-chip-warn {
    background: rgba(250, 204, 21, 0.14);
    border-color: rgba(250, 204, 21, 0.42);
    color: var(--acwm-highlight);
}
.acwm-chip-dim {
    background: transparent;
    border-style: dashed;
    color: var(--acwm-muted);
}
.acwm-answer-card {
    background: linear-gradient(165deg, rgba(22, 23, 27, 0.98), rgba(12, 13, 16, 0.98));
    border: 1px solid var(--acwm-line);
    border-top: 3px solid var(--acwm-accent);
    border-radius: 16px;
    padding: 1.05rem 1.25rem 1.15rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
}
.acwm-answer-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.75rem;
}
.acwm-answer-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 2rem;
    height: 2rem;
    border-radius: 10px;
    background: rgba(250, 204, 21, 0.16);
    font-size: 1.05rem;
}
.acwm-answer-body {
    color: var(--acwm-body);
    font-size: 0.98rem;
    line-height: 1.62;
}
.acwm-answer-body p {
    margin: 0 0 0.65rem;
}
.acwm-answer-body p:last-child {
    margin-bottom: 0;
}
.acwm-answer-body ul,
.acwm-answer-body ol {
    margin: 0.2rem 0 0.7rem;
    padding-left: 1.35rem;
}
.acwm-answer-body li {
    margin: 0.18rem 0;
}
.acwm-answer-body .acwm-answer-h {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 1.02rem;
    margin: 0.65rem 0 0.3rem;
}
.acwm-answer-body .acwm-answer-h:first-child {
    margin-top: 0;
}
.acwm-answer-body strong {
    color: #F8FAFC;
}
.acwm-answer-body code {
    background: #121316;
    color: #FBBF24;
    padding: 0.05rem 0.3rem;
    border-radius: 5px;
    font-size: 0.88em;
}
.acwm-answer-body a {
    color: var(--acwm-accent);
    text-decoration: underline;
}

/* ── Budget usage bar ───────────────────────────────────────── */
.acwm-usage {
    margin-top: 0.5rem;
}
.acwm-usage-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    color: var(--acwm-muted);
    font-size: 0.76rem;
    margin-bottom: 0.28rem;
}
.acwm-usage-head strong {
    color: var(--acwm-ink);
}
.acwm-usage-track {
    height: 0.5rem;
    border-radius: 999px;
    background: rgba(190, 192, 198, 0.14);
    border: 1px solid var(--acwm-line);
    overflow: hidden;
}
.acwm-usage-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #06B6D4, #22D3EE);
    transition: width 0.3s ease;
}
.acwm-usage-fill.acwm-usage-over {
    background: linear-gradient(90deg, #F59E0B, #FACC15);
}

/* ── Executed-pipeline ribbon ───────────────────────────────── */
.acwm-ribbon {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.15rem 0 0.45rem;
}
@media (max-width: 820px) {
    .acwm-ribbon {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.acwm-ribbon-step {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    min-width: 0;
    padding: 0.5rem 0.6rem;
    border-radius: 12px;
    border: 1px solid var(--acwm-line);
    background: var(--acwm-surface);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.acwm-ribbon-step:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.3);
}
.acwm-ribbon-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.5rem;
    height: 1.5rem;
    padding: 0 0.3rem;
    border-radius: 999px;
    background: rgba(190, 192, 198, 0.16);
    color: var(--acwm-muted);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.7rem;
    font-weight: 700;
}
.acwm-ribbon-label {
    color: var(--acwm-body);
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.2;
}
.acwm-step-active {
    border-color: rgba(34, 211, 238, 0.45);
    background: linear-gradient(150deg, rgba(34, 211, 238, 0.16), rgba(12, 13, 16, 0.95));
    box-shadow: inset 0 0 0 1px rgba(34, 211, 238, 0.08);
}
.acwm-step-active .acwm-ribbon-num {
    background: var(--acwm-accent);
    color: #06202A;
}
.acwm-step-active .acwm-ribbon-label {
    color: var(--acwm-ink);
}
.acwm-step-standby {
    border-style: dashed;
    border-color: rgba(250, 204, 21, 0.45);
    background: rgba(250, 204, 21, 0.06);
}
.acwm-step-standby .acwm-ribbon-num {
    background: rgba(250, 204, 21, 0.18);
    color: var(--acwm-highlight);
}
.acwm-step-off {
    border-style: dashed;
    opacity: 0.48;
}
.acwm-ribbon-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    margin-bottom: 0.35rem;
    color: var(--acwm-muted);
    font-size: 0.72rem;
}
.acwm-legend-dot {
    display: inline-block;
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 999px;
    margin-right: 0.3rem;
    vertical-align: middle;
}
.acwm-legend-active {
    background: var(--acwm-accent);
}
.acwm-legend-standby {
    background: var(--acwm-highlight);
}
.acwm-legend-off {
    background: #6B6E76;
}

/* ── Citation cards ─────────────────────────────────────────── */
.acwm-source-list {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 0.75rem;
    margin-top: 0.35rem;
}
.acwm-source-card {
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 12px;
    overflow: hidden;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.acwm-source-card:hover {
    border-color: rgba(34, 211, 238, 0.55);
    box-shadow: 0 8px 18px rgba(0, 0, 0, 0.3);
}
.acwm-source-card summary {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.65rem 0.8rem;
    cursor: pointer;
    list-style: none;
    color: var(--acwm-ink);
    font-weight: 600;
    font-size: 0.88rem;
}
.acwm-source-card summary::-webkit-details-marker {
    display: none;
}
.acwm-source-card summary::after {
    content: "▾";
    margin-left: auto;
    color: var(--acwm-muted);
    transition: transform 0.15s ease;
}
.acwm-source-card[open] summary::after {
    transform: rotate(180deg);
}
.acwm-source-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.5rem;
    height: 1.5rem;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.16);
    color: var(--acwm-accent);
    font-size: 0.75rem;
    font-weight: 700;
    flex-shrink: 0;
}
.acwm-source-name {
    white-space: normal;
    overflow-wrap: anywhere;
}
.acwm-source-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    padding: 0 0.8rem 0.25rem 2.8rem;
}
.acwm-source-chip {
    padding: 0.08rem 0.45rem;
    border-radius: 999px;
    background: rgba(190, 192, 198, 0.10);
    border: 1px solid var(--acwm-line);
    color: var(--acwm-muted);
    font-size: 0.68rem;
}
.acwm-source-text {
    padding: 0.15rem 0.85rem 0.85rem;
    color: var(--acwm-body);
    font-size: 0.84rem;
    line-height: 1.5;
    overflow-wrap: anywhere;
}
.acwm-source-text p {
    margin: 0 0 0.5rem;
}
.acwm-source-text p:last-child {
    margin-bottom: 0;
}
.acwm-source-raw {
    padding: 0.65rem 0.8rem 0.7rem;
    color: var(--acwm-body);
    font-size: 0.84rem;
}

/* ── Settings page: notices, sections, live meters ──────────── */
.acwm-chip-ok {
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.45);
    color: #34D399;
}
.acwm-chip-bad {
    background: rgba(251, 113, 133, 0.14);
    border-color: rgba(251, 113, 133, 0.50);
    color: #FB7185;
}
.acwm-notice-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.35rem 0 0.65rem;
}
@media (max-width: 820px) {
    .acwm-notice-grid {
        grid-template-columns: 1fr;
    }
}
.acwm-notice-card {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    padding: 0.75rem 0.9rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 12px;
}
.acwm-notice-warn {
    border-left-color: var(--acwm-highlight);
}
.acwm-notice-icon {
    font-size: 1.1rem;
    line-height: 1.3;
}
.acwm-notice-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.86rem;
    margin-bottom: 0.15rem;
}
.acwm-notice-text {
    color: var(--acwm-muted);
    font-size: 0.79rem;
    line-height: 1.45;
}
.acwm-form-section {
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
    margin: 1.05rem 0 0.5rem;
    padding: 0.55rem 0.8rem;
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.10), transparent 75%);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 0 10px 10px 0;
}
.acwm-form-section-icon {
    font-size: 1.05rem;
    line-height: 1.3;
}
.acwm-form-section-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.92rem;
}
.acwm-form-section-desc {
    color: var(--acwm-muted);
    font-size: 0.76rem;
    line-height: 1.4;
    margin-top: 0.1rem;
}
.acwm-weight-panel,
.acwm-lambda-panel {
    margin: 0.45rem 0 0.35rem;
    padding: 0.7rem 0.85rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-radius: 12px;
}
.acwm-weight-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    color: var(--acwm-muted);
    font-size: 0.76rem;
    margin-bottom: 0.45rem;
}
.acwm-weight-bar {
    display: flex;
    height: 0.6rem;
    border-radius: 999px;
    overflow: hidden;
    background: rgba(190, 192, 198, 0.12);
    border: 1px solid var(--acwm-line);
}
.acwm-weight-seg {
    display: block;
    height: 100%;
    transition: width 0.25s ease;
}
.acwm-weight-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    margin-top: 0.45rem;
    color: var(--acwm-body);
    font-size: 0.74rem;
}
.acwm-weight-item {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}
.acwm-weight-item strong {
    color: var(--acwm-ink);
}
.acwm-weight-dot {
    display: inline-block;
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 999px;
}
.acwm-lambda-track {
    position: relative;
    height: 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--acwm-line);
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.55), rgba(250, 204, 21, 0.55));
}
.acwm-lambda-marker {
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 0.85rem;
    height: 0.85rem;
    border-radius: 999px;
    background: var(--acwm-ink);
    border: 2px solid #040405;
    box-shadow: 0 0 0 2px rgba(226, 228, 233, 0.35);
}
.acwm-lambda-ends {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    margin-top: 0.35rem;
    color: var(--acwm-muted);
    font-size: 0.72rem;
}

/* ── Evaluation page: cards, callouts, grids ────────────────── */
.acwm-eval-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 0.75rem;
    margin: 0.3rem 0 0.45rem;
}
.acwm-eval-card {
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    padding: 0.85rem 0.95rem 0.9rem;
    background: linear-gradient(160deg, rgba(22, 23, 27, 0.96), rgba(12, 13, 16, 0.96));
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 14px;
    transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.acwm-eval-card:hover {
    border-color: var(--acwm-accent);
    border-left-color: var(--acwm-highlight);
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
}
.acwm-eval-card-head {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}
.acwm-eval-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.9rem;
    height: 1.9rem;
    border-radius: 10px;
    background: rgba(250, 204, 21, 0.14);
    font-size: 1.05rem;
    flex-shrink: 0;
}
.acwm-eval-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.95rem;
    line-height: 1.25;
}
.acwm-eval-body {
    color: var(--acwm-body);
    font-size: 0.84rem;
    line-height: 1.48;
}
.acwm-eval-tag {
    align-self: flex-start;
    margin-top: 0.05rem;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.25);
    color: var(--acwm-accent);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.72rem;
    white-space: normal;
}
.acwm-eval-callout {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    padding: 0.85rem 1rem;
    margin: 0.35rem 0 0.6rem;
    background: linear-gradient(120deg, rgba(250, 204, 21, 0.10), rgba(12, 13, 16, 0.92));
    border: 1px solid rgba(250, 204, 21, 0.35);
    border-left: 3px solid var(--acwm-highlight);
    border-radius: 14px;
}
.acwm-eval-callout-icon {
    font-size: 1.25rem;
    line-height: 1.3;
}
.acwm-eval-callout-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.94rem;
    margin-bottom: 0.15rem;
}
.acwm-eval-callout-text {
    color: var(--acwm-body);
    font-size: 0.84rem;
    line-height: 1.5;
}

/* ── Blurred auras behind highlights, cards, charts & forms ─── */
.acwm-chip-method,
.acwm-chip-warn,
.acwm-chip-ok,
.acwm-eval-tag,
.acwm-stage-formula,
.acwm-ribbon-num,
.acwm-stage-num {
    box-shadow: 0 0 14px rgba(255, 255, 255, 0.10);
}
.acwm-chip-warn {
    box-shadow: 0 0 14px rgba(250, 204, 21, 0.20);
}
.acwm-chip-ok {
    box-shadow: 0 0 14px rgba(52, 211, 153, 0.18);
}
.acwm-answer-card,
.acwm-notice-card,
.acwm-form-section {
    box-shadow:
        0 0 24px rgba(255, 255, 255, 0.055),
        0 12px 28px rgba(0, 0, 0, 0.22);
}
.acwm-eval-callout {
    box-shadow:
        0 0 24px rgba(250, 204, 21, 0.12),
        0 12px 28px rgba(0, 0, 0, 0.22);
}
.acwm-eval-card:hover,
.acwm-stage-card:hover {
    box-shadow:
        0 0 26px rgba(255, 255, 255, 0.09),
        0 8px 20px rgba(0, 0, 0, 0.35);
}
[data-testid="stForm"] {
    background: linear-gradient(165deg, rgba(22, 23, 27, 0.92), rgba(12, 13, 16, 0.92));
    border: 1px solid var(--acwm-line);
    border-radius: 16px;
    padding: 1rem 1.05rem 0.9rem;
    box-shadow:
        0 0 26px rgba(255, 255, 255, 0.055),
        0 12px 30px rgba(0, 0, 0, 0.25);
}
[data-testid="stPlotlyChart"] {
    background: linear-gradient(160deg, rgba(22, 23, 27, 0.94), rgba(12, 13, 16, 0.94));
    border: 1px solid var(--acwm-line);
    border-radius: 14px;
    padding: 0.35rem;
    margin-bottom: 0.35rem;
    box-shadow:
        0 0 22px rgba(255, 255, 255, 0.05),
        0 10px 24px rgba(0, 0, 0, 0.20);
    overflow: hidden;
}
[data-testid="stDataFrame"] {
    box-shadow:
        0 0 22px rgba(255, 255, 255, 0.045),
        0 10px 24px rgba(0, 0, 0, 0.20);
}
[data-testid="stExpander"] {
    box-shadow:
        0 0 18px rgba(255, 255, 255, 0.04),
        0 8px 20px rgba(0, 0, 0, 0.18);
}

/* ── Inspection trace card ──────────────────────────────────── */
.acwm-trace-card {
    margin-bottom: 0.7rem;
    border-top-color: var(--acwm-highlight);
}
.acwm-trace-card .acwm-answer-top {
    margin-bottom: 0.35rem;
}
.acwm-trace-label {
    color: var(--acwm-muted);
    font-size: 0.72rem;
    font-weight: 650;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin: 0.35rem 0 0.18rem;
}
.acwm-trace-question {
    color: var(--acwm-ink);
    font-size: 1.02rem;
    font-weight: 600;
    line-height: 1.5;
    overflow-wrap: anywhere;
}

/* ── Overview: live eight-stage flow ────────────────────────── */
.acwm-stage-flow {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1.05rem 1.35rem;
    margin: 0.45rem 0 0.25rem;
}
.acwm-stage-flow .acwm-stage-card {
    position: relative;
    gap: 0.4rem;
    padding: 0.78rem 0.85rem 0.82rem;
}
.acwm-stage-flow .acwm-stage-title {
    font-size: 0.9rem;
    line-height: 1.25;
}
.acwm-stage-flow .acwm-stage-desc {
    font-size: 0.79rem;
    line-height: 1.42;
}
.acwm-stage-flow .acwm-stage-formula {
    font-size: 0.7rem;
}
/* Directional connectors, drawn with borders only (no glyphs, no emoji). */
.acwm-stage-flow .acwm-stage-card::after,
.acwm-stage-flow .acwm-stage-card::before {
    content: "";
    position: absolute;
    width: 0.4rem;
    height: 0.4rem;
    border-top: 1.5px solid rgba(34, 211, 238, 0.42);
    border-right: 1.5px solid rgba(34, 211, 238, 0.42);
    pointer-events: none;
}
.acwm-stage-flow .acwm-stage-card::after {
    top: 50%;
    right: -0.86rem;
    transform: translateY(-50%) rotate(45deg);
}
.acwm-stage-flow .acwm-stage-card::before {
    display: none;
    left: 50%;
    bottom: -0.8rem;
    transform: translateX(-50%) rotate(135deg);
}
.acwm-stage-flow .acwm-stage-card:nth-child(4n)::after {
    display: none;
}
.acwm-stage-flow .acwm-stage-card:nth-child(4n)::before {
    display: block;
}
.acwm-stage-flow .acwm-stage-card:last-child::after,
.acwm-stage-flow .acwm-stage-card:last-child::before {
    display: none;
}
@media (max-width: 1100px) {
    .acwm-stage-flow {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .acwm-stage-flow .acwm-stage-card:nth-child(4n)::after {
        display: block;
    }
    .acwm-stage-flow .acwm-stage-card:nth-child(2n)::after {
        display: none;
    }
    .acwm-stage-flow .acwm-stage-card:nth-child(4n)::before {
        display: none;
    }
    .acwm-stage-flow .acwm-stage-card:nth-child(2n)::before {
        display: block;
    }
    .acwm-stage-flow .acwm-stage-card:last-child::after,
    .acwm-stage-flow .acwm-stage-card:last-child::before {
        display: none;
    }
}
@media (max-width: 620px) {
    .acwm-stage-flow {
        grid-template-columns: 1fr;
    }
    .acwm-stage-flow .acwm-stage-card::after {
        display: none;
    }
    .acwm-stage-flow .acwm-stage-card::before {
        display: block;
    }
    .acwm-stage-flow .acwm-stage-card:last-child::before {
        display: none;
    }
}

/* ── Overview: configuration provenance badge ───────────────── */
.acwm-config-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    margin: 0.15rem 0 0.55rem;
    padding: 0.3rem 0.7rem;
    border-radius: 999px;
    background: rgba(250, 204, 21, 0.10);
    border: 1px solid rgba(250, 204, 21, 0.38);
    color: var(--acwm-highlight);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.74rem;
    font-weight: 650;
    letter-spacing: 0.01em;
}
.acwm-config-dot {
    display: inline-block;
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 999px;
    background: var(--acwm-highlight);
    box-shadow: 0 0 10px rgba(250, 204, 21, 0.45);
}

/* ── Mono utility + corpus telemetry strip ─────────────────── */
.acwm-mono,
code.acwm-mono {
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.76rem;
    letter-spacing: 0.01em;
}
.acwm-telemetry-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    margin: 0.25rem 0 0.6rem;
    padding: 0.45rem 0.75rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 10px;
    color: var(--acwm-body);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.76rem;
}
.acwm-telemetry-item {
    color: var(--acwm-body);
    white-space: normal;
}
.acwm-telemetry-value {
    color: var(--acwm-ink);
    font-weight: 650;
}
.acwm-telemetry-sep {
    color: var(--acwm-muted);
}
.acwm-inline-config {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.3rem;
    margin: 0.1rem 0 0.55rem;
    padding: 0.28rem 0.65rem;
    border: 1px solid var(--acwm-line);
    border-radius: 999px;
    background: var(--acwm-surface);
    color: var(--acwm-muted);
    font-size: 0.74rem;
    line-height: 1.45;
}
.acwm-inline-config code,
.acwm-inline-config .acwm-inline-value {
    font-family: "Cascadia Code", Consolas, monospace;
    color: var(--acwm-body);
    background: transparent;
    padding: 0;
}

/* ── Corpus readiness strip (Ask page) ─────────────────────── */
.acwm-readiness-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin: 0.2rem 0 0.7rem;
    padding: 0.42rem 0.75rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-line);
    border-radius: 10px;
    color: var(--acwm-body);
    font-size: 0.78rem;
}
.acwm-readiness-ready {
    border-left-color: var(--acwm-accent);
}
.acwm-readiness-empty {
    border-left-color: var(--acwm-highlight);
}
.acwm-readiness-dot {
    display: inline-block;
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 999px;
    background: var(--acwm-muted);
    flex-shrink: 0;
}
.acwm-readiness-ready .acwm-readiness-dot {
    background: var(--acwm-accent);
    box-shadow: 0 0 10px rgba(34, 211, 238, 0.45);
}
.acwm-readiness-empty .acwm-readiness-dot {
    background: var(--acwm-highlight);
    box-shadow: 0 0 10px rgba(250, 204, 21, 0.40);
}
.acwm-readiness-label {
    color: var(--acwm-muted);
    font-weight: 600;
}
.acwm-readiness-value {
    color: var(--acwm-ink);
    font-family: "Cascadia Code", Consolas, monospace;
    font-weight: 650;
}
.acwm-readiness-state {
    color: var(--acwm-accent);
    font-weight: 650;
}
.acwm-readiness-empty .acwm-readiness-state {
    color: var(--acwm-highlight);
}

/* ── Execution trace bar (Ask result) ──────────────────────── */
.acwm-trace-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem 0.5rem;
    margin: 0.35rem 0 0.6rem;
    padding: 0.5rem 0.75rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-top: 2px solid var(--acwm-accent);
    border-radius: 12px;
}
.acwm-trace-item {
    display: inline-flex;
    align-items: baseline;
    gap: 0.3rem;
    padding: 0.18rem 0.55rem;
    border: 1px solid var(--acwm-line);
    border-radius: 999px;
    background: var(--acwm-surface-2);
    font-size: 0.75rem;
    color: var(--acwm-body);
}
.acwm-trace-key {
    color: var(--acwm-muted);
    font-weight: 600;
}
.acwm-trace-val {
    color: var(--acwm-ink);
    font-family: "Cascadia Code", Consolas, monospace;
    font-weight: 650;
}

/* ── Funnel + latency header (Inspection page) ─────────────── */
.acwm-funnel {
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    margin: 0.35rem 0 0.6rem;
    padding: 0.55rem 0.8rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-highlight);
    border-radius: 12px;
}
.acwm-funnel-step {
    color: var(--acwm-ink);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.78rem;
    font-weight: 600;
}
.acwm-funnel-arrow {
    color: var(--acwm-accent);
    margin: 0 0.3rem;
    font-family: "Cascadia Code", Consolas, monospace;
}
.acwm-funnel-meta {
    color: var(--acwm-highlight);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.78rem;
    font-weight: 600;
}
.acwm-funnel-latency {
    color: var(--acwm-muted);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.72rem;
    line-height: 1.45;
    overflow-wrap: anywhere;
}

/* ── HTML data tables (documents, scoring) ─────────────────── */
.acwm-table-wrap {
    margin: 0.35rem 0 0.65rem;
    overflow-x: auto;
    border: 1px solid var(--acwm-line);
    border-radius: 12px;
    background: var(--acwm-surface);
}
table.acwm-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.78rem;
    color: var(--acwm-body);
}
table.acwm-table thead th {
    position: sticky;
    top: 0;
    padding: 0.55rem 0.65rem;
    background: var(--acwm-surface-2);
    border-bottom: 1px solid var(--acwm-line);
    color: var(--acwm-muted);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-align: left;
    white-space: nowrap;
}
table.acwm-table tbody td {
    padding: 0.45rem 0.65rem;
    border-bottom: 1px solid rgba(38, 40, 47, 0.7);
    vertical-align: top;
}
table.acwm-table tbody tr:last-child td {
    border-bottom: none;
}
table.acwm-table tbody tr:hover {
    background: rgba(34, 211, 238, 0.05);
}
table.acwm-doc-table td:first-child,
table.acwm-doc-table td:last-child,
table.acwm-scoring-table td:nth-child(1),
table.acwm-scoring-table td:nth-child(2) {
    white-space: nowrap;
}
table.acwm-doc-table code,
table.acwm-scoring-table code {
    color: var(--acwm-ink);
    background: transparent;
    padding: 0;
}
table.acwm-table td:first-child {
    color: var(--acwm-accent);
    font-weight: 600;
}

/* ── Provenance passage cards ──────────────────────────────── */
.acwm-provenance-list {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 0.65rem;
    margin: 0.35rem 0 0.6rem;
}
.acwm-passage-card {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    padding: 0.65rem 0.8rem;
    background: var(--acwm-surface);
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 12px;
}
.acwm-passage-compressed {
    border-left-color: var(--acwm-highlight);
    background: linear-gradient(160deg, rgba(250, 204, 21, 0.07), rgba(12, 13, 16, 0.96));
}
.acwm-prov-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
}
.acwm-prov-chunk {
    color: var(--acwm-ink);
    font-weight: 650;
    overflow-wrap: anywhere;
}
.acwm-prov-tokens {
    margin-left: auto;
    color: var(--acwm-muted);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.72rem;
}
.acwm-prov-meta {
    color: var(--acwm-muted);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.7rem;
    line-height: 1.4;
    overflow-wrap: anywhere;
}
.acwm-prov-text {
    color: var(--acwm-body);
    font-size: 0.8rem;
    line-height: 1.48;
    overflow-wrap: anywhere;
}
.acwm-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
    border: 1px solid var(--acwm-line);
    font-size: 0.68rem;
    font-weight: 650;
    letter-spacing: 0.01em;
    white-space: nowrap;
}
.acwm-badge-retained {
    background: rgba(34, 211, 238, 0.12);
    border-color: rgba(34, 211, 238, 0.42);
    color: var(--acwm-accent);
}
.acwm-badge-compressed {
    background: rgba(250, 204, 21, 0.14);
    border-color: rgba(250, 204, 21, 0.45);
    color: var(--acwm-highlight);
}

/* ── Actionable empty state (Inspection page) ──────────────── */
.acwm-empty-state {
    margin: 0.5rem 0 0.75rem;
    padding: 1rem 1.1rem;
    background: linear-gradient(165deg, rgba(22, 23, 27, 0.96), rgba(12, 13, 16, 0.96));
    border: 1px solid var(--acwm-line);
    border-left: 3px solid var(--acwm-accent);
    border-radius: 14px;
}
.acwm-empty-title {
    color: var(--acwm-ink);
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.2rem;
}
.acwm-empty-text {
    color: var(--acwm-muted);
    font-size: 0.82rem;
    line-height: 1.5;
}

/* ── Ask method hint: live spec line ───────────────────────── */
.acwm-method-spec {
    margin-top: 0.3rem;
    color: var(--acwm-accent);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 0.72rem;
    line-height: 1.45;
    overflow-wrap: anywhere;
}

/* ── Pill-shaped Ask composer (+  [input]  ↑) ───────────────── */
[data-testid="stElementContainer"]:has(.acwm-pill-mark),
.element-container:has(.acwm-pill-mark) {
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark),
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) {
    display: flex;
    flex-direction: column;
    gap: 0 !important;
    background: #2C3D52;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    padding: 0.35rem 0.55rem !important;
    margin: 0.35rem 0 0.85rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.38);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark):focus-within,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark):focus-within {
    border-color: rgba(34, 211, 238, 0.55);
    box-shadow:
        0 0 0 3px rgba(34, 211, 238, 0.14),
        0 8px 24px rgba(0, 0, 0, 0.38);
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stHorizontalBlock"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 0.35rem !important;
    width: 100% !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:first-child,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:first-child,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:last-child,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:last-child {
    flex: 0 0 42px !important;
    width: 42px !important;
    min-width: 42px !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:nth-child(2),
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:nth-child(2) {
    flex: 1 1 auto !important;
    min-width: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stVerticalBlock"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
/* Borderless text input */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-baseweb="input"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-baseweb="input"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-baseweb="base-input"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-baseweb="base-input"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) input,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: var(--acwm-ink) !important;
    font-size: 1rem !important;
    line-height: 1.4 !important;
    padding: 0.55rem 0.25rem !important;
    min-height: 40px !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) input::placeholder,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) input::placeholder {
    color: #9AA5B4 !important;
    opacity: 1 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="InputInstructions"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="InputInstructions"] {
    display: none !important;
}
/* Circular + and ↑ icon buttons */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) button,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) button {
    width: 40px !important;
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    margin: 0 !important;
    border-radius: 999px !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--acwm-ink) !important;
    box-shadow: none !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) button p,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) button p {
    margin: 0 !important;
    font-size: 1.4rem !important;
    font-weight: 300 !important;
    line-height: 1 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) button:hover,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) button:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
    color: #FFFFFF !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:last-child button:hover,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:last-child button:hover {
    background: var(--acwm-accent-soft) !important;
    border-color: rgba(34, 211, 238, 0.45) !important;
    color: var(--acwm-accent) !important;
}
/* Hide the dropdown chevron that st.popover appends next to "+" */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] button svg,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] button svg,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] button [data-testid="stIconMaterial"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] button [data-testid="stIconMaterial"] {
    display: none !important;
}
/* ── Pill-shaped Ask composer (+  [input]  ↑) ───────────────── */
[data-testid="stElementContainer"]:has(.acwm-pill-mark),
.element-container:has(.acwm-pill-mark) {
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark),
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) {
    display: flex;
    flex-direction: column;
    gap: 0 !important;
    background: #2C3D52;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    padding: 0.35rem 0.55rem !important;
    margin: 0.35rem 0 0.85rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.38);
    overflow: visible;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark):focus-within,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark):focus-within {
    border-color: rgba(34, 211, 238, 0.55);
    box-shadow:
        0 0 0 3px rgba(34, 211, 238, 0.14),
        0 8px 24px rgba(0, 0, 0, 0.38);
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stHorizontalBlock"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 0.35rem !important;
    width: 100% !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:first-child,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:first-child,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:last-child,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:last-child {
    flex: 0 0 42px !important;
    width: 42px !important;
    min-width: 42px !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:nth-child(2),
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:nth-child(2) {
    flex: 1 1 auto !important;
    min-width: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stVerticalBlock"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-baseweb="input"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-baseweb="input"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-baseweb="base-input"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-baseweb="base-input"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) input,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: var(--acwm-ink) !important;
    font-size: 1rem !important;
    line-height: 1.4 !important;
    padding: 0.55rem 0.25rem !important;
    min-height: 40px !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) input::placeholder,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) input::placeholder {
    color: #9AA5B4 !important;
    opacity: 1 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="InputInstructions"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="InputInstructions"] {
    display: none !important;
}
/* Circular + and ↑ buttons only (won't affect buttons inside popover body) */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > button,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > button,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > div > button,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > div > button,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:first-child [data-testid="stButton"] > button,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:first-child [data-testid="stButton"] > button,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:last-child [data-testid="stButton"] > button,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:last-child [data-testid="stButton"] > button {
    width: 40px !important;
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    margin: 0 !important;
    border-radius: 999px !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--acwm-ink) !important;
    box-shadow: none !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > button p,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > button p,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > div > button p,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > div > button p,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:first-child [data-testid="stButton"] > button p,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:first-child [data-testid="stButton"] > button p,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:last-child [data-testid="stButton"] > button p,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:last-child [data-testid="stButton"] > button p {
    margin: 0 !important;
    font-size: 1.4rem !important;
    font-weight: 300 !important;
    line-height: 1 !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > button:hover,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > button:hover,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > div > button:hover,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > div > button:hover,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:first-child [data-testid="stButton"] > button:hover,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:first-child [data-testid="stButton"] > button:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
    color: #FFFFFF !important;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stColumn"]:last-child [data-testid="stButton"] > button:hover,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="column"]:last-child [data-testid="stButton"] > button:hover {
    background: var(--acwm-accent-soft) !important;
    border-color: rgba(34, 211, 238, 0.45) !important;
    color: var(--acwm-accent) !important;
}
/* Hide dropdown chevron appended next to "+" */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > button svg,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > button svg,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > div > button svg,
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > div > button svg,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > button [data-testid="stIconMaterial"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > button [data-testid="stIconMaterial"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .acwm-pill-mark) [data-testid="stPopover"] > div > button [data-testid="stIconMaterial"],
[data-testid="stVerticalBlock"]:has(> .element-container .acwm-pill-mark) [data-testid="stPopover"] > div > button [data-testid="stIconMaterial"] {
    display: none !important;
}
""").replace("__RING_SVG__", _RING_SVG).replace("__STALE_TEXTURE_SVG__", _STALE_TEXTURE_SVG).replace("__BUBBLES_A_SVG__", _BUBBLES_A_SVG).replace("__BUBBLES_B_SVG__", _BUBBLES_B_SVG)


def inject_theme() -> None:
    """Inject the dashboard stylesheet once per page render."""
    st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)
