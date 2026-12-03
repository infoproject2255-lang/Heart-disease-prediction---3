import math
import os
import pickle
import re

import numpy as np
import Orange
import streamlit as st

# ------------------------------------------------------------
# HeartIQ | Cardiovascular Risk Analytics
# Educational demonstration only. Not a clinical diagnostic tool.
# Keep heart_model.pkcls in the same folder as this file.
# ------------------------------------------------------------

st.set_page_config(
    page_title="HeartIQ | Cardiovascular Analytics",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "heart_model.pkcls"

st.session_state.setdefault("active_page", "Overview")
st.session_state.setdefault("go_to_assessment", False)

if st.session_state["go_to_assessment"]:
    st.session_state["active_page"] = "Patient assessment"
    st.session_state["go_to_assessment"] = False

# ------------------------------ Styling ------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #070b14;
        --panel: rgba(12, 19, 33, .66);
        --panel-2: rgba(14, 23, 40, .72);
        --line: rgba(225, 235, 255, .19);
        --muted: #c0cada;
        --text: #f5f7ff;
        --accent: #ff5576;
        --accent-2: #ff8b6a;
        --cyan: #5ed7e8;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        color: var(--text);
        /* Anatomical human-heart illustration by Patrick J. Lynch, CC BY 2.5.
           The image is a page background only; all Streamlit widgets stay interactive. */
        background:
          linear-gradient(90deg, rgba(5, 8, 19, .94) 0%, rgba(8, 10, 24, .82) 42%, rgba(10, 8, 22, .55) 72%, rgba(7, 8, 18, .72) 100%),
          radial-gradient(ellipse at 78% 35%, rgba(255, 58, 105, .20), transparent 38%),
          url("https://upload.wikimedia.org/wikipedia/commons/a/a0/Heart_anterior_exterior_view.jpg")
          72% center / cover fixed no-repeat,
          #070b14;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] { background: rgba(7, 11, 20, .22); }
    [data-testid="stSidebar"] {
        background: rgba(7, 13, 25, .78);
        border-right: 1px solid rgba(225, 235, 255, .18);
        backdrop-filter: blur(26px) saturate(150%);
        -webkit-backdrop-filter: blur(26px) saturate(150%);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.4rem; }
    .block-container { max-width: 1380px; padding-top: 2rem; padding-bottom: 4rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f5f7ff; }
    p, label, span { color: inherit; }
    .brand {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem; font-weight: 700; letter-spacing: -.04em;
        color: #fff; margin-bottom: .15rem;
    }
    .brand span { color: var(--accent); }
    .side-caption { color: var(--muted); font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; }
    .eyebrow {
        color: #ff91a6; font-size: .72rem; font-weight: 700;
        letter-spacing: .17em; text-transform: uppercase; margin-bottom: .45rem;
    }
    .hero {
        border: 1px solid rgba(255, 190, 205, .25);
        background: linear-gradient(115deg, rgba(88, 24, 48, .62), rgba(10, 21, 38, .72) 58%, rgba(14, 43, 57, .62));
        border-radius: 24px; padding: 2rem 2.2rem; margin-bottom: 1.2rem;
        box-shadow: 0 22px 65px rgba(0,0,0,.32), inset 0 1px 0 rgba(255,255,255,.12);
        backdrop-filter: blur(22px) saturate(155%);
        -webkit-backdrop-filter: blur(22px) saturate(155%);
        position: relative; overflow: hidden;
    }
    .hero:after {
        content: "♥"; position: absolute; right: 4%; top: -35px;
        font-size: 190px; color: rgba(255,255,255,.035); transform: rotate(-12deg);
    }
    .hero h1 { font-size: clamp(2rem, 4vw, 3.1rem); margin: 0 0 .45rem 0; }
    .hero p { color: #c3cee0; max-width: 720px; margin: 0; line-height: 1.65; }
    .pill {
        display: inline-block; border: 1px solid rgba(255,130,155,.38);
        background: rgba(255,85,118,.12); color: #ff9caf;
        border-radius: 999px; padding: .32rem .72rem; font-size: .7rem;
        font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
        margin-bottom: .8rem;
    }
    .panel {
        background: linear-gradient(145deg, rgba(20, 30, 49, .72), rgba(8, 16, 30, .64));
        border: 1px solid var(--line);
        border-radius: 18px; padding: 1.2rem 1.3rem;
        box-shadow: 0 16px 42px rgba(0,0,0,.25), inset 0 1px 0 rgba(255,255,255,.10);
        backdrop-filter: blur(20px) saturate(150%);
        -webkit-backdrop-filter: blur(20px) saturate(150%);
        margin-bottom: 1rem;
    }
    .panel-title { color: #f4f7ff; font-weight: 700; font-size: 1rem; margin-bottom: .2rem; }
    .panel-sub { color: var(--muted); font-size: .82rem; margin-bottom: .9rem; }
    .stat {
        background: linear-gradient(145deg, rgba(25, 38, 61, .78), rgba(10, 19, 34, .72));
        border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem;
        min-height: 108px;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.10), 0 12px 30px rgba(0,0,0,.18);
        backdrop-filter: blur(18px) saturate(145%);
        -webkit-backdrop-filter: blur(18px) saturate(145%);
    }
    .stat-label { color: #91a0b8; font-size: .76rem; text-transform: uppercase; letter-spacing: .1em; }
    .stat-value { color: #fff; font-family: 'Space Grotesk'; font-size: 1.8rem; font-weight: 700; margin-top: .25rem; }
    .stat-note { color: #9eacc1; font-size: .75rem; margin-top: .1rem; }
    .section-kicker {
        color: #ff829b; font-size: .73rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase; margin: .4rem 0 .8rem;
    }
    .disclaimer {
        border: 1px solid rgba(94,215,232,.2); border-left: 3px solid var(--cyan);
        border-radius: 12px; background: rgba(20,55,69,.28);
        color: #b9c9d8; padding: .85rem 1rem; font-size: .82rem; line-height: 1.5;
        margin: .8rem 0 1.2rem;
    }
    div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] > div > div {
        background: rgba(7, 15, 29, .78) !important; color: #f5f7ff !important;
        border: 1px solid rgba(210,225,255,.25) !important; border-radius: 11px !important;
    }
    div[data-testid="stSelectbox"] svg, div[data-testid="stNumberInput"] button {
        color: #f5f7ff !important;
    }
    div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea {
        background: rgba(7, 15, 29, .78) !important;
        color: #f5f7ff !important;
        border: 1px solid rgba(210,225,255,.25) !important;
        border-radius: 11px !important;
    }
    div[data-testid="stNumberInput"] input:focus, div[data-testid="stSelectbox"] > div > div:focus-within {
        border-color: #ff718d !important; box-shadow: 0 0 0 2px rgba(255,85,118,.15) !important;
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] button {
        border-radius: 12px; border: 1px solid rgba(255,180,193,.3);
        background: linear-gradient(100deg, #f04468, #c52d59);
        color: white; font-weight: 700; padding: .68rem 1.1rem;
        box-shadow: 0 8px 24px rgba(225,29,72,.22); transition: .18s ease;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px); border-color: #ff9caf; color: white;
        box-shadow: 0 12px 28px rgba(225,29,72,.32);
    }
    div[data-testid="stMetric"] {
        background: rgba(13, 23, 40, .72);
        border: 1px solid var(--line);
        padding: .9rem 1rem; border-radius: 14px;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
    }
    [data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, #f04468, #ff9b72); }
    .gauge-wrap { display:flex; align-items:center; justify-content:center; padding:1.2rem 0 .4rem; }
    .gauge {
        width: 205px; height: 205px; border-radius: 50%;
        display:flex; align-items:center; justify-content:center;
        background: conic-gradient(#ff6381 var(--pct), #24334b 0);
        position:relative; box-shadow: 0 0 40px rgba(255,85,118,.12);
    }
    .gauge:before { content:""; position:absolute; inset:13px; border-radius:50%; background:rgba(8, 17, 31, .94); border:1px solid rgba(220,230,255,.20); }
    .gauge-inner { position:relative; text-align:center; }
    .gauge-number { color:#fff; font-family:'Space Grotesk'; font-size:2.35rem; font-weight:700; line-height:1.1; }
    .gauge-caption { color:#9eacc1; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; margin-top:.35rem; }
    .small-muted { color:#c0cada; font-size:.78rem; }
    div[data-testid="stForm"], div[data-testid="stExpander"] {
        background: rgba(10, 18, 32, .58);
        border: 1px solid rgba(225,235,255,.16);
        border-radius: 18px;
        padding: .65rem;
        backdrop-filter: blur(18px) saturate(145%);
        -webkit-backdrop-filter: blur(18px) saturate(145%);
    }
    div[data-testid="stAlert"] {
        background: rgba(10, 24, 39, .78);
        border: 1px solid rgba(225,235,255,.18);
        backdrop-filter: blur(14px);
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    label {
        color: #eef3ff;
    }
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #c0cada !important;
    }
    /* Keep focus indicators visible for keyboard users. */
    button:focus-visible, input:focus-visible, select:focus-visible {
        outline: 2px solid #ff91a6 !important;
        outline-offset: 2px !important;
    }
    @media (prefers-reduced-transparency: reduce) {
        .hero, .panel, .stat, [data-testid="stSidebar"], div[data-testid="stForm"] {
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
            background-color: rgba(9, 17, 31, .96);
        }
    }

    /* HeartIQ glass-dashboard refinement */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, rgba(23, 34, 59, .88), rgba(9, 14, 29, .82)) !important;
        box-shadow: 12px 0 45px rgba(0,0,0,.24), inset -1px 0 rgba(255,255,255,.10);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #cbd5e8 !important;
        font-weight: 700;
        letter-spacing: .12em;
        font-size: .72rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        border: 1px solid transparent;
        border-radius: 14px;
        padding: .55rem .65rem;
        margin: .18rem 0;
        transition: background .2s ease, border-color .2s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255,255,255,.08);
        border-color: rgba(255,255,255,.12);
    }
    .block-container {
        max-width: 1500px;
        padding-top: 1.35rem;
        padding-bottom: 3rem;
    }
    .hero {
        min-height: 255px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        border: 1px solid rgba(255, 170, 195, .32);
        background:
          linear-gradient(105deg, rgba(17, 19, 39, .88), rgba(38, 24, 51, .58) 56%, rgba(12, 24, 43, .42));
        box-shadow: 0 22px 70px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.16);
        backdrop-filter: blur(20px) saturate(155%);
        -webkit-backdrop-filter: blur(20px) saturate(155%);
    }
    .hero:after {
        content: "♥";
        right: 5%;
        top: -55px;
        font-size: clamp(150px, 20vw, 260px);
        color: rgba(255, 135, 165, .09);
        text-shadow: 0 0 55px rgba(255, 74, 119, .18);
    }
    .pill {
        border-color: rgba(255,150,177,.48);
        background: rgba(255,83,126,.18);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.10);
    }
    .panel, .stat, div[data-testid="stMetric"],
    div[data-testid="stForm"], div[data-testid="stExpander"] {
        background: linear-gradient(145deg, rgba(45, 48, 75, .72), rgba(15, 20, 39, .70)) !important;
        border: 1px solid rgba(232, 224, 255, .23) !important;
        box-shadow: 0 18px 48px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.13);
        backdrop-filter: blur(22px) saturate(155%);
        -webkit-backdrop-filter: blur(22px) saturate(155%);
    }
    .panel { border-radius: 20px; }
    .stat { border-radius: 18px; }
    .panel-title, .stat-value, .hero h1 { text-shadow: 0 2px 18px rgba(0,0,0,.22); }
    .panel-sub, .stat-note, .small-muted { color: #d0d5e5 !important; }
    .stat-label { color: #d9dced !important; }
    .disclaimer {
        background: rgba(25, 42, 59, .68);
        border-color: rgba(112, 218, 232, .28);
        color: #e0e9f4;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
    }
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea {
        background: rgba(15, 20, 39, .78) !important;
        color: #f7f7ff !important;
        border: 1px solid rgba(228, 224, 255, .27) !important;
        border-radius: 13px !important;
        min-height: 2.8rem;
    }
    div[data-testid="stNumberInput"] input::placeholder,
    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #b8bfd2 !important;
    }
    div[data-testid="stForm"] {
        padding: 1.1rem 1.15rem .8rem;
        border-radius: 22px;
    }
    div[data-testid="stFormSubmitButton"] button,
    div.stButton > button {
        min-height: 2.85rem;
        border-radius: 999px;
        background: linear-gradient(105deg, #ff6688, #c93b70) !important;
        border: 1px solid rgba(255, 208, 220, .48) !important;
        box-shadow: 0 10px 30px rgba(231, 54, 105, .30), inset 0 1px 0 rgba(255,255,255,.25);
    }
    div[data-testid="stFormSubmitButton"] button:hover,
    div.stButton > button:hover {
        filter: brightness(1.10);
        transform: translateY(-1px);
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    label { color: #f0f1fa; }
    [data-testid="stCaptionContainer"] { color: #c7cde0 !important; }
    [data-testid="stAlert"] {
        background: rgba(20, 31, 52, .82);
        border: 1px solid rgba(225,235,255,.20);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
    }
    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .hero { min-height: 220px; padding: 1.4rem; }
        .hero:after { right: -2%; top: 5px; font-size: 130px; }
    }
    @media (prefers-reduced-transparency: reduce) {
        .hero, .panel, .stat, div[data-testid="stMetric"],
        div[data-testid="stForm"], div[data-testid="stExpander"] {
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
            background: rgba(13, 19, 35, .97) !important;
        }
    }


    /* Reference-inspired HeartIQ dashboard composition */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, rgba(30, 43, 70, .90), rgba(12, 16, 34, .86)) !important;
        border: 1px solid rgba(210,225,255,.24);
        border-radius: 0 26px 26px 0;
        box-shadow: 12px 0 55px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.14);
    }
    [data-testid="stSidebar"] .brand { font-size: 1.7rem; }
    [data-testid="stSidebar"] .brand:before { content: "♡ "; color:#ff7c99; }
    [data-testid="stSidebar"] .side-caption { letter-spacing: 0; text-transform:none; font-size:.78rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255,255,255,.025); border: 1px solid rgba(255,255,255,.055);
        border-radius: 14px; padding: .72rem .8rem; margin: .35rem 0;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(100deg, rgba(255,104,137,.78), rgba(104,66,104,.72));
        border-color: rgba(255,190,205,.35); box-shadow: 0 8px 25px rgba(255,74,119,.18);
    }
    .block-container { max-width: 1600px; padding-top: .8rem; padding-bottom: 2rem; }
    .hero-layout {
        min-height: 300px; margin: 0 0 1rem; padding: 2.2rem 2.4rem;
        border: 1px solid rgba(255,190,210,.30); border-radius: 26px;
        position: relative; overflow: hidden;
        background:
          linear-gradient(90deg, rgba(9,11,26,.96) 0%, rgba(14,13,32,.84) 38%, rgba(21,13,32,.30) 75%, rgba(12,12,26,.25) 100%),
          url("https://upload.wikimedia.org/wikipedia/commons/a/a0/Heart_anterior_exterior_view.jpg") 76% 42% / cover no-repeat,
          rgba(9,12,26,.92);
        box-shadow: 0 22px 70px rgba(0,0,0,.36), inset 0 1px 0 rgba(255,255,255,.16);
    }
    .hero-copy { max-width: 48%; position:relative; z-index:1; }
    .hero-kicker { color:#ffc1d0; font-size:.72rem; letter-spacing:.15em; font-weight:700; }
    .hero-layout h1 { font-size:clamp(2.6rem,5vw,4rem); line-height:1.02; letter-spacing:-.045em; margin:.8rem 0 .7rem; }
    .hero-layout h1 span { color:#ff7897; }
    .hero-layout p { color:#e1ddea; font-size:1.05rem; line-height:1.4; }
    .hero-note {
        display:inline-block; margin-top:.7rem; padding:.65rem 1rem;
        border:1px solid rgba(255,160,190,.35); border-radius:999px;
        color:#ffe5ec; background:rgba(255,255,255,.08); backdrop-filter:blur(14px);
        font-size:.7rem; letter-spacing:.08em;
    }
    .glass-heading { display:flex; gap:.8rem; align-items:center; padding:.75rem .9rem; margin:.1rem 0 .5rem; color:#fff; font-size:1.2rem; }
    .glass-heading small { display:block; color:#d1ccdf; font-size:.76rem; font-weight:400; margin-top:.15rem; }
    .glass-icon { font-size:1.8rem; color:#f7c5d5; }
    .side-glass-card {
        border:1px solid rgba(230,220,255,.25); border-radius:20px; padding:1.15rem 1.1rem;
        margin:.2rem 0 .85rem; background:linear-gradient(145deg,rgba(65,54,86,.74),rgba(25,24,48,.76));
        box-shadow:0 15px 40px rgba(0,0,0,.24),inset 0 1px 0 rgba(255,255,255,.14);
        backdrop-filter:blur(22px) saturate(150%); -webkit-backdrop-filter:blur(22px) saturate(150%);
    }
    .side-card-title { color:#fff; font-weight:700; font-size:.98rem; margin-bottom:.7rem; }
    .side-glass-card p { color:#ddd8e8; font-size:.82rem; line-height:1.55; margin:0; }
    .side-card-foot { color:#bfc3d5; font-size:.72rem; margin-top:.8rem; }
    .side-glass-card ul { padding-left:1.1rem; margin:.3rem 0 0; color:#e7e3ef; font-size:.8rem; line-height:1.8; }
    .side-glass-card li::marker { color:#70dfb0; }
    .side-glass-card.warning { border-color:rgba(255,170,110,.34); }
    .inner-page-head { padding:.5rem 0 1rem; }
    div[data-testid="stForm"] {
        padding:1rem 1.05rem .8rem; border-radius:22px;
        background:linear-gradient(145deg,rgba(76,65,96,.72),rgba(24,25,49,.76)) !important;
    }
    div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] > div > div {
        min-height:2.45rem; border-radius:12px !important; background:rgba(29,30,55,.62) !important;
    }
    div[data-testid="stWidgetLabel"] p { font-size:.82rem; font-weight:600; }
    div[data-testid="stFormSubmitButton"] button {
        min-height:2.8rem; border-radius:999px; padding:0 2rem;
        background:linear-gradient(100deg,#ff6688,#c33b70) !important;
    }
    @media (max-width:1050px) { .hero-copy { max-width:65%; } .hero-layout { background-position:65% center; } }
    @media (max-width:760px) { .hero-copy { max-width:100%; } .hero-layout { padding:1.4rem; min-height:260px; } }


    /* TRUE LIQUID-GLASS OVERRIDE — transparent surfaces, visible backdrop, optical highlights */
    :root {
        --glass-edge: rgba(255,255,255,.30);
        --glass-fill: rgba(255,255,255,.105);
        --glass-shadow: 0 22px 60px rgba(0,0,0,.30);
    }

    /* Let the heart artwork remain visible behind the glass instead of painting over it. */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    .block-container,
    [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"] {
        background-color: transparent !important;
    }

    /* Glass surfaces: high blur + low-opacity tint + bright top edge. */
    .panel, .stat, .side-glass-card,
    div[data-testid="stMetric"],
    div[data-testid="stForm"],
    div[data-testid="stExpander"],
    [data-testid="stAlert"] {
        position: relative;
        overflow: hidden;
        background:
            linear-gradient(135deg, rgba(255,255,255,.17), rgba(255,255,255,.045) 42%, rgba(255,255,255,.075)),
            rgba(23, 27, 51, .24) !important;
        border: 1px solid var(--glass-edge) !important;
        box-shadow: var(--glass-shadow), inset 0 1px 0 rgba(255,255,255,.34),
                    inset 0 -1px 0 rgba(255,255,255,.07) !important;
        backdrop-filter: blur(32px) saturate(180%) contrast(108%) !important;
        -webkit-backdrop-filter: blur(32px) saturate(180%) contrast(108%) !important;
    }
    .panel::before, .stat::before, .side-glass-card::before,
    div[data-testid="stMetric"]::before, div[data-testid="stForm"]::before {
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 1px;
        pointer-events: none;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,.72), transparent);
        opacity: .8;
    }
    .panel, .side-glass-card { border-radius: 24px !important; }
    .stat, div[data-testid="stMetric"] { border-radius: 20px !important; }

    /* The hero is a transparent glass window over the anatomical image. */
    .hero-layout {
        background:
            linear-gradient(90deg, rgba(10,11,28,.48), rgba(20,13,34,.20) 62%, rgba(10,12,27,.10)),
            url("https://upload.wikimedia.org/wikipedia/commons/a/a0/Heart_anterior_exterior_view.jpg") 76% 42% / cover no-repeat !important;
        border: 1px solid rgba(255,255,255,.38) !important;
        box-shadow: 0 28px 80px rgba(0,0,0,.38), inset 0 1px 0 rgba(255,255,255,.42) !important;
    }

    /* Sidebar is also glass, not a solid dark slab. */
    [data-testid="stSidebar"] > div {
        background: linear-gradient(145deg, rgba(255,255,255,.14), rgba(255,255,255,.035)),
                    rgba(15,20,42,.30) !important;
        border-right: 1px solid rgba(255,255,255,.30) !important;
        backdrop-filter: blur(34px) saturate(185%) !important;
        -webkit-backdrop-filter: blur(34px) saturate(185%) !important;
        box-shadow: inset -1px 0 rgba(255,255,255,.15), 12px 0 50px rgba(0,0,0,.20);
    }

    /* Inputs look like inset glass controls but retain normal Streamlit behavior. */
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea {
        background: rgba(13,17,38,.30) !important;
        border: 1px solid rgba(255,255,255,.28) !important;
        box-shadow: inset 0 1px 8px rgba(0,0,0,.16), inset 0 1px 0 rgba(255,255,255,.12) !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
    }

    /* Pink-violet glass CTA with a reflective edge. */
    div[data-testid="stFormSubmitButton"] button,
    div.stButton > button {
        background: linear-gradient(110deg, rgba(255,111,157,.88), rgba(172,92,190,.78)) !important;
        border: 1px solid rgba(255,255,255,.42) !important;
        box-shadow: 0 12px 32px rgba(220,75,145,.28), inset 0 1px 0 rgba(255,255,255,.48) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
    }

    /* Keep labels bright enough over imagery and translucent surfaces. */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    label { color: rgba(250,248,255,.96) !important; }
    [data-testid="stCaptionContainer"] { color: rgba(224,222,240,.88) !important; }

    @media (prefers-reduced-transparency: reduce) {
        .panel, .stat, .side-glass-card, div[data-testid="stMetric"],
        div[data-testid="stForm"], [data-testid="stSidebar"] > div {
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            background: rgba(20,24,44,.94) !important;
        }
    }

    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------ Model ------------------------------
@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def format_scalar_label(val) -> str:
    num = float(val)
    return str(int(num)) if num.is_integer() else str(num)


def predict_heart_disease_prob(orange_model, values_map: dict):
    domain = orange_model.domain
    normalized_lookup = {normalize_name(k): v for k, v in values_map.items()}

    def lookup_feature_value(attr_name: str):
        if attr_name in values_map:
            return values_map[attr_name]
        norm = normalize_name(attr_name)
        if norm in normalized_lookup:
            return normalized_lookup[norm]
        if "=" in attr_name:
            base_part, cat_part = attr_name.split("=", 1)
            base_norm = normalize_name(base_part)
            if base_norm in normalized_lookup:
                selected_val = normalized_lookup[base_norm]
                if selected_val is not None and not np.isnan(float(selected_val)):
                    return 1.0 if format_scalar_label(selected_val) == cat_part.strip() else 0.0
        return np.nan

    def to_orange_value(attr, raw_val) -> float:
        if raw_val is None:
            return np.nan
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            return np.nan
        if np.isnan(num_val) or np.isinf(num_val):
            return np.nan
        if attr.is_discrete:
            label = format_scalar_label(num_val)
            if label in attr.values:
                return float(attr.values.index(label))
            str_raw = str(raw_val)
            if str_raw in attr.values:
                return float(attr.values.index(str_raw))
            return np.nan
        return num_val

    row = []
    missing = []
    for attr in domain.attributes:
        raw = lookup_feature_value(attr.name)
        converted = to_orange_value(attr, raw)
        if np.isnan(converted) or np.isinf(converted):
            missing.append(attr.name)
        row.append(converted)

    if missing:
        raise ValueError("Missing or invalid model attributes: " + ", ".join(missing))

    table = Orange.data.Table.from_list(domain, [row])
    probs = orange_model(table[0], orange_model.Probs)
    pos_idx = 1 if len(probs) > 1 else 0
    class_var = domain.class_var
    if class_var is not None and class_var.is_discrete and "1" in class_var.values:
        pos_idx = class_var.values.index("1")
    probability = float(probs[pos_idx])
    neg_idx = 0 if (len(probs) > 1 and pos_idx == 1) else (1 if len(probs) > 1 else 0)
    neg_probability = float(probs[neg_idx]) if len(probs) > 1 else 1.0 - probability
    return probability, neg_probability, list(probs), pos_idx, row




def render_patient_assessment(model):
    st.markdown('<div class="eyebrow">WORKSPACE / PATIENT ASSESSMENT</div>', unsafe_allow_html=True)
    st.title("Patient profile")
    st.markdown('<div class="panel-sub">Enter the 13 attributes expected by the trained model. Defaults are example values.</div>', unsafe_allow_html=True)

    with st.form("patient_profile_form"):
        st.markdown('<div class="section-kicker">01 — Baseline profile & vitals</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Age (years)", 1, 120, 54, 1)
            sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "0 — Female" if x == 0 else "1 — Male")
        with b:
            trestbps = st.number_input("Resting blood pressure (mm Hg)", 50, 260, 130, 1)
            chol = st.number_input("Serum cholesterol (mg/dl)", 80, 700, 240, 1)
        with c:
            fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1], format_func=lambda x: "0 — No" if x == 0 else "1 — Yes")
            thalach = st.number_input("Maximum heart rate achieved (bpm)", 40, 250, 150, 1)

        st.markdown('<div class="section-kicker">02 — Cardiac & diagnostic markers</div>', unsafe_allow_html=True)
        d, e = st.columns(2)
        with d:
            cp = st.selectbox("Chest pain type (cp)", [0, 1, 2, 3], format_func=lambda x: {
                0: "0 — Typical / code 0", 1: "1 — Atypical angina",
                2: "2 — Non-anginal pain", 3: "3 — Asymptomatic / code 3"
            }[x])
            restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2], format_func=lambda x: {
                0: "0 — Normal", 1: "1 — ST-T wave abnormality", 2: "2 — Left ventricular hypertrophy"
            }[x])
            exang = st.selectbox("Exercise-induced angina (exang)", [0, 1], format_func=lambda x: "0 — No" if x == 0 else "1 — Yes")
        with e:
            oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 10.0, 1.0, 0.1)
            slope = st.selectbox("Peak exercise ST slope (slope)", [0, 1, 2], format_func=lambda x: {
                0: "0 — Upsloping / code 0", 1: "1 — Flat / code 1", 2: "2 — Downsloping / code 2"
            }[x])
            ca = st.selectbox("Major vessels coloured (ca)", [0, 1, 2, 3, 4])

        st.markdown('<div class="section-kicker">03 — Additional marker</div>', unsafe_allow_html=True)
        thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3], index=2, format_func=lambda x: {
            0: "0 — Null / code 0", 1: "1 — Fixed defect", 2: "2 — Normal", 3: "3 — Reversible defect"
        }[x])

        submitted = st.form_submit_button("Run model prediction", use_container_width=True)

    if submitted:
        values = {
            "age": float(age), "sex": float(sex), "cp": float(cp),
            "trestbps": float(trestbps), "chol": float(chol), "fbs": float(fbs),
            "restecg": float(restecg), "thalach": float(thalach),
            "exang": float(exang), "oldpeak": float(oldpeak),
            "slope": float(slope), "ca": float(ca), "thal": float(thal),
        }
        try:
            prob, neg_prob, raw_probs, pos_idx, mapped_row = predict_heart_disease_prob(model, values)
            st.session_state["last_prediction"] = {
                "prob": prob, "neg_prob": neg_prob, "raw_probs": raw_probs,
                "mapped_row": mapped_row, "values": values,
            }
            st.success("Model inference completed.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        pct = result["prob"] * 100
        st.markdown("### Latest model output")
        g1, g2 = st.columns([1, 1.35])
        with g1:
            st.markdown(
                f'<div class="panel"><div class="panel-title">Target class probability</div>'
                f'<div class="gauge-wrap"><div class="gauge" style="--pct:{pct:.2f}%">'
                f'<div class="gauge-inner"><div class="gauge-number">{pct:.1f}%</div>'
                f'<div class="gauge-caption">Target class 1</div></div></div></div>'
                f'<div class="small-muted" style="text-align:center">Statistical output from this trained model</div></div>',
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown('<div class="panel"><div class="panel-title">Probability comparison</div><div class="panel-sub">Model class outputs</div>', unsafe_allow_html=True)
            st.metric("Target class (1)", f"{pct:.1f}%")
            st.progress(min(max(result["prob"], 0.0), 1.0))
            st.metric("Non-target class (0)", f'{result["neg_prob"] * 100:.1f}%')
            st.progress(min(max(result["neg_prob"], 0.0), 1.0))
            st.markdown("</div>", unsafe_allow_html=True)
        st.caption("These percentages describe the model's output classes; they should not be interpreted as a clinical diagnosis or personal medical risk.")
        with st.expander("Inspect mapped input vector and calculation"):
            st.write("**Mapped input vector (Orange feature order):**")
            st.code(str(result["mapped_row"]))
            p = min(max(result["prob"], 1e-12), 1 - 1e-12)
            logit = math.log(p / (1 - p))
            sigmoid = 1 / (1 + math.exp(-logit))
            st.write(f"Log-odds / logit: `{logit:.5f}`")
            st.write(f"Sigmoid check: `{sigmoid:.6f}`")

# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown('<div class="brand">Heart<span>IQ</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="side-caption">Cardiovascular analytics</div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Patient assessment", "Prediction analytics", "Model information"],
        key="active_page",
        label_visibility="visible",
    )
    st.write("")
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    model = load_model(MODEL_PATH)
    if model is None:
        st.error("Model file not found")
    else:
        st.success("Orange model loaded")
    st.markdown('<div class="small-muted">Logistic Regression · Orange Data Mining</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="small-muted">Educational demonstration interface</div>', unsafe_allow_html=True)

# ------------------------------ Header ------------------------------
if page == "Overview":
    st.markdown(
        """
        <section class="hero-layout">
          <div class="hero-copy">
            <div class="hero-kicker">CARDIOVASCULAR RISK ANALYTICS</div>
            <h1>Your Heart.<br><span>Our Analysis.</span></h1>
            <p>Advanced Machine Learning for<br>Cardiovascular Risk Prediction</p>
            <div class="hero-note">POWERED BY ORANGE · LOGISTIC REGRESSION</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="inner-page-head"><span class="hero-kicker">HEARTIQ · CARDIOVASCULAR ANALYTICS</span></div>',
        unsafe_allow_html=True,
    )

# ------------------------------ Overview ------------------------------
if page == "Overview":
    main_col, info_col = st.columns([2.55, 0.85], gap="medium")
    with main_col:
        st.markdown(
            '<div class="glass-heading"><span class="glass-icon">♟</span><div><b>Patient Input</b><small>Enter the patient details below</small></div></div>',
            unsafe_allow_html=True,
        )
        render_patient_assessment(model)
    with info_col:
        st.markdown(
            """
            <div class="side-glass-card">
              <div class="side-card-title">ⓘ &nbsp; About This Project</div>
              <p>A machine learning model that predicts the risk of heart disease using clinical parameters, built with Orange Data Mining.</p>
              <div class="side-card-foot">Educational project · Model demonstration</div>
            </div>
            <div class="side-glass-card highlights">
              <div class="side-card-title">★ &nbsp; Key Highlights</div>
              <ul>
                <li>Logistic Regression Model</li>
                <li>Interactive Dashboard</li>
                <li>Detailed Analysis</li>
                <li>Educational Purpose</li>
              </ul>
            </div>
            <div class="side-glass-card warning">
              <div class="side-card-title">⚠ &nbsp; Disclaimer</div>
              <p>This is an educational demonstration and not a clinical diagnosis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open full assessment", use_container_width=True):
            st.session_state["active_page"] = "Patient assessment"
            st.rerun()

# ------------------------------ Patient assessment ------------------------------
elif page == "Patient assessment":
    render_patient_assessment(model)

# ------------------------------ Prediction analytics ------------------------------
elif page == "Prediction analytics":
    st.markdown('<div class="eyebrow">WORKSPACE / ANALYTICS</div>', unsafe_allow_html=True)
    st.title("Prediction analytics")
    result = st.session_state.get("last_prediction")
    if not result:
        st.info("No prediction is available yet. Run a model prediction from Patient assessment first.")
    else:
        p = result["prob"]
        q = result["neg_prob"]
        x, y = st.columns(2)
        with x:
            st.markdown('<div class="panel"><div class="panel-title">Class probability distribution</div><div class="panel-sub">Latest model output</div>', unsafe_allow_html=True)
            st.bar_chart({"Probability": {"Target class (1)": p, "Non-target class (0)": q}}, height=260)
            st.markdown("</div>", unsafe_allow_html=True)
        with y:
            st.markdown('<div class="panel"><div class="panel-title">Input profile snapshot</div><div class="panel-sub">Values supplied to the model</div>', unsafe_allow_html=True)
            st.json(result["values"])
            st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Visual analytics are descriptive summaries of the model output, not clinical interpretation.")

# ------------------------------ Model information ------------------------------
else:
    st.markdown('<div class="eyebrow">WORKSPACE / MODEL INFORMATION</div>', unsafe_allow_html=True)
    st.title("About the prediction engine")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel"><div class="panel-title">Model architecture</div><div class="panel-sub">Current inference configuration</div>', unsafe_allow_html=True)
        st.markdown("**Algorithm**  \nLogistic Regression")
        st.markdown("**ML platform**  \nOrange Data Mining")
        st.markdown("**Model artifact**  \n`heart_model.pkcls`")
        st.markdown("**Input attributes**  \n13 features")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="panel-title">How to read the output</div><div class="panel-sub">Understanding model probabilities</div>', unsafe_allow_html=True)
        st.write("The model returns probabilities for its output classes. The interface displays the probability associated with target class `1` and the other class.")
        st.write("The model's output depends on its training data, feature definitions, preprocessing, and validation quality.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.warning("This project is an educational machine-learning demonstration. It is not a medical device and must not be used to make healthcare decisions.")
