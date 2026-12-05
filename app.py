import base64
from collections import deque
from datetime import datetime
import html
import io
import json
import math
import os
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
import Orange
import pandas as pd
from PIL import Image
import streamlit as st

# ------------------------------------------------------------
# HeartIQ | Cardiovascular Risk Analytics
# Educational demonstration only. Not a clinical diagnostic tool.
# Keep heart_model.pkcls and background.png in the same folder.
# ------------------------------------------------------------

st.set_page_config(
    page_title="HeartIQ | Cardiovascular Risk Analytics",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "heart_model.pkcls"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_CLINICAL_VALUES = {
    "age": 54,
    "sex": 1,
    "cp": 0,
    "trestbps": 130,
    "chol": 240,
    "fbs": 0,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 0,
    "ca": 0,
    "thal": 2,
}

SAMPLE_PROFILES = {
    "Low-Risk Sample": {
        "user_name": "Low-Risk Sample",
        "gmail_id": "lowrisk.sample@gmail.com",
        "phone_number": "+91 98765 43210",
        "age": 41,
        "sex": 0,
        "cp": 2,
        "trestbps": 116,
        "chol": 188,
        "fbs": 0,
        "restecg": 0,
        "thalach": 174,
        "exang": 0,
        "oldpeak": 0.0,
        "slope": 0,
        "ca": 0,
        "thal": 2,
    },
    "Moderate-Risk Sample": {
        "user_name": "Moderate-Risk Sample",
        "gmail_id": "moderaterisk.sample@gmail.com",
        "phone_number": "+91 98765 43211",
        "age": 55,
        "sex": 1,
        "cp": 1,
        "trestbps": 136,
        "chol": 244,
        "fbs": 0,
        "restecg": 1,
        "thalach": 148,
        "exang": 0,
        "oldpeak": 1.4,
        "slope": 1,
        "ca": 1,
        "thal": 2,
    },
    "High-Risk Sample": {
        "user_name": "High-Risk Sample",
        "gmail_id": "highrisk.sample@gmail.com",
        "phone_number": "+91 98765 43212",
        "age": 66,
        "sex": 1,
        "cp": 3,
        "trestbps": 162,
        "chol": 312,
        "fbs": 1,
        "restecg": 2,
        "thalach": 116,
        "exang": 1,
        "oldpeak": 2.8,
        "slope": 2,
        "ca": 3,
        "thal": 3,
    },
}

st.session_state.setdefault("active_page", "Overview")
st.session_state.setdefault("go_to_assessment", False)
st.session_state.setdefault("form_inputs", dict(DEFAULT_CLINICAL_VALUES))
st.session_state.setdefault("form_seed", 0)
st.session_state.setdefault("user_name", "")
st.session_state.setdefault("gmail_id", "")
st.session_state.setdefault("phone_number", "")
st.session_state.setdefault("prediction_history", [])
st.session_state.setdefault("mask_contact_export", False)
st.session_state.setdefault("invert_class_mapping", True)

# Apply pending page switch BEFORE instantiating st.radio(..., key="active_page")
if st.session_state.get("go_to_assessment"):
    st.session_state["active_page"] = "Patient assessment"
    st.session_state["go_to_assessment"] = False


def remove_outer_white_bg(pil_img: Image.Image) -> Image.Image:
    """Flood-fill outer white background to transparent without erasing eye/teeth highlights."""
    rgba = pil_img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)

    is_white = (r >= 225) & (g >= 225) & (b >= 225)
    visited = np.zeros((h, w), dtype=bool)
    q = deque()

    for x in range(w):
        if is_white[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_white[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_white[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_white[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_white[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    for _ in range(2):
        prev = visited.copy()
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if not visited[y, x]:
                    min_c = min(int(r[y, x]), int(g[y, x]), int(b[y, x]))
                    if min_c >= 205 and (
                        prev[y - 1, x] or prev[y + 1, x] or prev[y, x - 1] or prev[y, x + 1]
                    ):
                        visited[y, x] = True

    arr[visited, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


@st.cache_data
def load_logo_data_uri(mtime_key: float) -> str | None:
    candidates = [
        os.path.join(BASE_DIR, "image_906840.jpg"),
        os.path.join(BASE_DIR, "image_906840.png"),
        os.path.join(BASE_DIR, "orange_logo.png"),
        os.path.join(BASE_DIR, "orange_logo.jpg"),
        os.path.join(BASE_DIR, "logo.png"),
        os.path.join(BASE_DIR, "logo.jpg"),
    ]
    for path in candidates:
        if os.path.exists(path) and os.path.isfile(path):
            with Image.open(path) as img:
                img.thumbnail((256, 256))
                clean_img = remove_outer_white_bg(img)
                buf = io.BytesIO()
                clean_img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/png;base64,{b64}"
    return None


def get_first_existing_mtime(paths: list[str]) -> float:
    for p in paths:
        if os.path.exists(p) and os.path.isfile(p):
            return os.path.getmtime(p)
    return 0.0


logo_candidates = [
    os.path.join(BASE_DIR, "image_906840.jpg"),
    os.path.join(BASE_DIR, "image_906840.png"),
    os.path.join(BASE_DIR, "orange_logo.png"),
    os.path.join(BASE_DIR, "orange_logo.jpg"),
    os.path.join(BASE_DIR, "logo.png"),
    os.path.join(BASE_DIR, "logo.jpg"),
]
logo_uri = load_logo_data_uri(get_first_existing_mtime(logo_candidates))

BUILTIN_ORANGE_LOGO_SVG = """
<svg viewBox="0 0 120 120" width="60" height="60" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="orangeBody" cx="45%" cy="32%" r="65%">
      <stop offset="0%" stop-color="#ffb13b"/>
      <stop offset="65%" stop-color="#ff7a1a"/>
      <stop offset="100%" stop-color="#e8580c"/>
    </radialGradient>
    <linearGradient id="leafGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2fe387"/>
      <stop offset="100%" stop-color="#139c57"/>
    </linearGradient>
  </defs>
  <path d="M58 24 C45 14, 46 3, 55 5 C63 7, 65 17, 61 24 Z" fill="url(#leafGrad)"/>
  <path d="M58 24 C63 14, 73 10, 77 16 C81 22, 72 27, 60 25 Z" fill="#17b968"/>
  <circle cx="60" cy="67" r="45" fill="url(#orangeBody)"/>
  <path d="M27 72 Q60 107 93 72 Q60 85 27 72 Z" fill="#59221d"/>
  <path d="M31 73 Q60 88 89 73 Q60 82 31 73 Z" fill="#fff6f2"/>
  <ellipse cx="60" cy="91" rx="16" ry="7" fill="#d95772"/>
  <path d="M46 43 Q60 36 74 43" fill="none" stroke="#2e231e" stroke-width="6" stroke-linecap="round"/>
  <circle cx="34" cy="54" r="20" fill="#fffaf0" stroke="#2e231e" stroke-width="6.5"/>
  <ellipse cx="37" cy="53" rx="6.5" ry="9" fill="#231c1a"/>
  <circle cx="40" cy="48" r="2.6" fill="#ffffff"/>
  <path d="M18 59 Q34 53 50 59 A17 17 0 0 1 18 59 Z" fill="#ff7326"/>
  <circle cx="86" cy="54" r="20" fill="#fffaf0" stroke="#2e231e" stroke-width="6.5"/>
  <ellipse cx="83" cy="53" rx="6.5" ry="9" fill="#231c1a"/>
  <circle cx="86" cy="48" r="2.6" fill="#ffffff"/>
  <path d="M70 59 Q86 53 102 59 A17 17 0 0 1 70 59 Z" fill="#ff7326"/>
</svg>
"""


@st.cache_data
def load_background_png_uri(mtime_key: float) -> str | None:
    candidates = [
        os.path.join(BASE_DIR, "background.png"),
        os.path.join(BASE_DIR, "Background.png"),
        os.path.join(BASE_DIR, "background.jpg"),
        os.path.join(BASE_DIR, "background.jpeg"),
        os.path.join(BASE_DIR, "background.webp"),
        os.path.join(BASE_DIR, "assets", "bg.png"),
        os.path.join(BASE_DIR, "assets", "bg.jpg"),
    ]
    for path in candidates:
        if os.path.exists(path) and os.path.isfile(path):
            ext = os.path.splitext(path)[1].lower()
            if ext in (".jpg", ".jpeg"):
                mime = "image/jpeg"
            elif ext == ".webp":
                mime = "image/webp"
            else:
                mime = "image/png"
            with open(path, "rb") as f:
                raw = f.read()
            if len(raw) > 100 and not raw.lstrip().startswith((b"<", b"import ", b"from ")):
                encoded = base64.b64encode(raw).decode("ascii")
                return f"data:{mime};base64,{encoded}"
    return None


bg_candidates = [
    os.path.join(BASE_DIR, "background.png"),
    os.path.join(BASE_DIR, "Background.png"),
    os.path.join(BASE_DIR, "background.jpg"),
    os.path.join(BASE_DIR, "background.jpeg"),
    os.path.join(BASE_DIR, "background.webp"),
    os.path.join(BASE_DIR, "assets", "bg.png"),
    os.path.join(BASE_DIR, "assets", "bg.jpg"),
]
bg_uri = load_background_png_uri(get_first_existing_mtime(bg_candidates))

if bg_uri:
    backdrop_css_bg = (
        f'linear-gradient(90deg, rgba(6, 9, 20, .14) 0%, rgba(8, 11, 24, .05) 55%, rgba(6, 9, 20, .02) 100%), '
        f'url("{bg_uri}") center center / cover no-repeat'
    )
else:
    backdrop_css_bg = (
        'linear-gradient(90deg, rgba(6, 9, 20, .28) 0%, rgba(8, 11, 24, .12) 55%, rgba(6, 9, 20, .04) 100%), '
        'url("https://upload.wikimedia.org/wikipedia/commons/a/a0/Heart_anterior_exterior_view.jpg") 72% 38% / cover no-repeat'
    )

if logo_uri:
    top_right_logo_html = (
        f'<div class="orange-top-logo" aria-label="Orange Data Mining Logo">'
        f'<img src="{logo_uri}" alt="Orange Data Mining Logo" />'
        f"</div>"
    )
else:
    top_right_logo_html = (
        f'<div class="orange-top-logo" aria-label="Orange Data Mining Logo">'
        f"{BUILTIN_ORANGE_LOGO_SVG}"
        f"</div>"
    )

# ------------------------------ Liquid Glass Styling ------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {{
        --bg: #060913;
        --glass-border: rgba(255, 255, 255, .26);
        --glass-rim: rgba(255, 255, 255, .42);
        --text: #f8f9ff;
        --muted: #e6e9f7;
        --accent: #ff6b8b;
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    .heartiq-fixed-bg {{
        position: fixed;
        inset: 0;
        width: 100vw;
        height: 100vh;
        z-index: 0;
        pointer-events: none;
        background-color: var(--bg);
        background: {backdrop_css_bg};
    }}

    .stApp {{
        color: var(--text);
        background: transparent !important;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main,
    [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"],
    [data-testid="stColumn"],
    [data-testid="element-container"] {{
        background: transparent !important;
        box-shadow: none !important;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main {{
        position: relative;
        z-index: 1;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .orange-top-logo {{
        position: fixed;
        top: 3.4rem;
        right: 1.45rem;
        z-index: 999;
        pointer-events: none;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        filter: drop-shadow(0 6px 16px rgba(0, 0, 0, .45));
    }}
    .orange-top-logo img,
    .orange-top-logo svg {{
        width: 60px;
        height: 60px;
        object-fit: contain;
        background: transparent !important;
    }}

    /* Liquid Glass Sidebar */
    [data-testid="stSidebar"] {{
        background: linear-gradient(165deg, rgba(255, 255, 255, .06), rgba(10, 14, 28, .22)) !important;
        border-right: 1px solid var(--glass-border);
        border-radius: 0 26px 26px 0;
        box-shadow: inset 0 1px 0 var(--glass-rim);
        backdrop-filter: blur(12px) saturate(145%);
        -webkit-backdrop-filter: blur(12px) saturate(145%);
    }}
    [data-testid="stSidebar"] > div {{
        padding-top: 1.35rem;
        background: transparent !important;
    }}
    [data-testid="stSidebar"] .brand {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -.03em;
        color: #fff;
        margin: 0 0 .15rem 0;
        padding: 0;
        display: flex;
        align-items: center;
        gap: .45rem;
        line-height: 1.15;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .75);
    }}
    [data-testid="stSidebar"] .brand span {{
        color: var(--accent);
    }}
    [data-testid="stSidebar"] .side-caption {{
        color: var(--muted);
        font-size: .8rem;
        margin: 0 0 .5rem 0;
        padding: 0;
        line-height: 1.4;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {{
        color: var(--muted) !important;
        font-weight: 700;
        letter-spacing: .12em;
        font-size: .7rem;
        margin-bottom: .35rem !important;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] {{
        gap: .35rem;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
        display: flex;
        align-items: center;
        background: rgba(255, 255, 255, .04);
        border: 1px solid rgba(255, 255, 255, .18);
        border-radius: 16px;
        padding: .65rem .88rem;
        margin: 0;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .22);
        backdrop-filter: blur(8px) saturate(140%);
        -webkit-backdrop-filter: blur(8px) saturate(140%);
        transition: all .18s ease;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background: rgba(255, 255, 255, .10);
        border-color: rgba(255, 255, 255, .34);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background: rgba(255, 107, 139, .22);
        border-color: rgba(255, 134, 164, .65);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .36);
    }}

    .block-container {{
        max-width: 1580px;
        padding-top: .85rem;
        padding-bottom: 2.5rem;
        background: transparent !important;
    }}

    h1, h2, h3 {{
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f8f9ff;
        margin-top: 0;
        line-height: 1.15;
        text-shadow: 0 2px 18px rgba(0, 0, 0, .75);
    }}

    .eyebrow {{
        color: #ff9cb2;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin: 0 0 .35rem 0;
        line-height: 1.3;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}

    /* Open Hero Typography */
    .hero-layout {{
        min-height: 245px;
        margin: 0 0 1.05rem;
        padding: 1.4rem .5rem;
        border: none !important;
        border-radius: 0 !important;
        position: relative;
        display: flex;
        align-items: center;
        background: transparent !important;
        box-shadow: none !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
    }}
    .hero-copy {{
        max-width: 55%;
        position: relative;
        z-index: 1;
        text-align: left;
    }}
    .hero-kicker {{
        color: #f4f6ff;
        font-size: .72rem;
        letter-spacing: .16em;
        font-weight: 700;
        text-transform: uppercase;
        margin: 0;
        line-height: 1.3;
        text-shadow: 0 2px 14px rgba(0, 0, 0, .82);
    }}
    .hero-layout h1 {{
        font-size: clamp(2.55rem, 4.9vw, 3.9rem);
        line-height: 1.04;
        letter-spacing: -.04em;
        margin: .55rem 0 .65rem;
        text-align: left;
        text-shadow: 0 4px 30px rgba(0, 0, 0, .82);
    }}
    .hero-layout h1 span {{
        color: #ff7e9c;
    }}
    .hero-layout p {{
        color: #f8f9ff;
        font-size: 1.05rem;
        line-height: 1.48;
        margin: 0 0 .45rem;
        text-align: left;
        text-shadow: 0 2px 20px rgba(0, 0, 0, .82);
    }}
    .hero-note {{
        display: inline-block;
        margin-top: .65rem;
        padding: .52rem 1.15rem;
        border: 1px solid rgba(255, 255, 255, .36);
        border-radius: 999px;
        color: #fff;
        background: rgba(255, 255, 255, .06);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .28);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        font-size: .7rem;
        font-weight: 600;
        letter-spacing: .10em;
        line-height: 1.2;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}

    /* Liquid Glass Form Card */
    div[data-testid="stForm"] {{
        padding: 1.35rem 1.45rem 1.15rem;
        border-radius: 26px !important;
        background: linear-gradient(145deg, rgba(255, 255, 255, .07), rgba(10, 14, 28, .18)) !important;
        border: 1px solid var(--glass-border) !important;
        box-shadow: inset 0 1px 0 var(--glass-rim) !important;
        backdrop-filter: blur(12px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(12px) saturate(145%) !important;
    }}

    .form-card-header {{
        display: flex;
        align-items: center;
        gap: .85rem;
        margin: 0 0 .85rem 0;
        padding-bottom: .75rem;
        border-bottom: 1px solid rgba(255, 255, 255, .16);
    }}
    .form-card-icon {{
        width: 42px;
        height: 42px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        background: rgba(255, 255, 255, .08);
        border: 1px solid rgba(255, 255, 255, .28);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .32);
        color: #f8f9ff;
    }}
    .form-card-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: #fff;
        margin: 0;
        line-height: 1.2;
        text-align: left;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .75);
    }}
    .form-card-sub {{
        font-size: .8rem;
        color: var(--muted);
        margin: .15rem 0 0 0;
        line-height: 1.35;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}

    /* Field Labels with Reference Cues */
    .field-label {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: .45rem;
        font-size: .82rem;
        font-weight: 600;
        color: #f8f9ff;
        margin: .45rem 0 .32rem 0;
        padding: 0;
        line-height: 1.3;
        text-align: left;
        text-shadow: 0 1px 14px rgba(0, 0, 0, .78);
    }}
    .field-label-left {{
        display: inline-flex;
        align-items: center;
        gap: .45rem;
    }}
    .field-label svg {{
        width: 14px;
        height: 14px;
        color: #d8dff2;
        flex-shrink: 0;
    }}
    .ref-cue {{
        font-size: .7rem;
        font-weight: 500;
        color: rgba(230, 233, 247, .82);
        background: rgba(255, 255, 255, .07);
        border: 1px solid rgba(255, 255, 255, .16);
        border-radius: 999px;
        padding: .1rem .5rem;
        white-space: nowrap;
    }}

    /* Liquid Glass Inputs */
    div[data-testid="stNumberInput"] > div,
    div[data-testid="stNumberInput"] > div > div,
    div[data-testid="stTextInput"] > div,
    div[data-testid="stTextInput"] > div > div,
    div[data-testid="stSelectbox"] > div,
    div[data-testid="stSelectbox"] > div > div,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    div[data-baseweb="select"] > div {{
        background: rgba(12, 16, 32, .34) !important;
        border: 1px solid rgba(255, 255, 255, .22) !important;
        border-radius: 16px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .24) !important;
        backdrop-filter: blur(8px) saturate(140%) !important;
        -webkit-backdrop-filter: blur(8px) saturate(140%) !important;
    }}
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input,
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {{
        background: transparent !important;
        background-color: transparent !important;
        color: #f8f9ff !important;
        min-height: 2.45rem;
        line-height: 1.35;
        text-align: left;
        border: none !important;
        box-shadow: none !important;
    }}
    div[data-testid="stNumberInput"] input::placeholder,
    div[data-testid="stTextInput"] input::placeholder {{
        color: rgba(235, 239, 252, .72) !important;
        opacity: 1 !important;
    }}
    div[data-testid="stSelectbox"] svg,
    div[data-testid="stNumberInput"] button {{
        background: transparent !important;
        color: #f8f9ff !important;
        border: none !important;
    }}
    div[data-testid="stNumberInput"] > div > div:focus-within,
    div[data-testid="stTextInput"] > div > div:focus-within,
    div[data-testid="stSelectbox"] > div > div:focus-within,
    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="select"] > div:focus-within {{
        border-color: rgba(255, 134, 164, .7) !important;
        box-shadow: 0 0 0 2px rgba(255, 107, 139, .18) !important;
    }}
    ul[data-baseweb="menu"],
    div[data-baseweb="popover"] > div {{
        background: rgba(14, 18, 34, .88) !important;
        border: 1px solid rgba(255, 255, 255, .22) !important;
        border-radius: 16px !important;
        backdrop-filter: blur(12px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(12px) saturate(145%) !important;
    }}
    li[role="option"] {{
        background: transparent !important;
        color: #f8f9ff !important;
    }}
    li[role="option"]:hover,
    li[aria-selected="true"] {{
        background: rgba(255, 107, 139, .24) !important;
    }}

    /* Checkbox styling */
    div[data-testid="stCheckbox"] label span {{
        color: #f8f9ff !important;
        font-size: .82rem !important;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}

    /* Liquid Glass Right Column Cards */
    .side-glass-card {{
        border: 1px solid var(--glass-border);
        border-radius: 24px;
        padding: 1.1rem 1.2rem;
        margin: 0 0 .9rem;
        text-align: left;
        background: linear-gradient(145deg, rgba(255, 255, 255, .07), rgba(10, 14, 28, .18));
        box-shadow: inset 0 1px 0 var(--glass-rim);
        backdrop-filter: blur(10px) saturate(145%);
        -webkit-backdrop-filter: blur(10px) saturate(145%);
    }}
    .side-card-title {{
        color: #fff;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        margin: 0 0 .55rem 0;
        padding: 0;
        line-height: 1.3;
        display: flex;
        align-items: center;
        gap: .45rem;
        text-align: left;
        text-shadow: 0 2px 14px rgba(0, 0, 0, .76);
    }}
    .side-glass-card p {{
        color: #f6f8ff;
        font-size: .83rem;
        line-height: 1.55;
        margin: 0;
        padding: 0;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .76);
    }}
    .side-card-foot {{
        color: var(--muted);
        font-size: .74rem;
        margin: .75rem 0 0 0;
        padding-top: .55rem;
        line-height: 1.35;
        text-align: left;
        border-top: 1px solid rgba(255, 255, 255, .16);
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}
    .side-glass-card ul {{
        list-style-position: outside;
        padding-left: 1.1rem;
        margin: .25rem 0 0 0;
        color: #f8f9ff;
        font-size: .82rem;
        line-height: 1.75;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .76);
    }}
    .side-glass-card li {{
        margin: 0;
        padding: 0;
    }}
    .side-glass-card li::marker {{
        color: #ffffff;
    }}
    .side-glass-card.warning {{
        border-color: rgba(255, 156, 178, .42);
    }}

    /* Liquid Glass Panels, Stats, Metrics & Expanders */
    .panel, .stat, div[data-testid="stMetric"], div[data-testid="stExpander"] {{
        border-radius: 24px !important;
        background: linear-gradient(145deg, rgba(255, 255, 255, .07), rgba(10, 14, 28, .18)) !important;
        border: 1px solid var(--glass-border) !important;
        box-shadow: inset 0 1px 0 var(--glass-rim) !important;
        backdrop-filter: blur(10px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(10px) saturate(145%) !important;
    }}
    .panel {{
        padding: 1.15rem 1.3rem;
        margin: 0 0 1rem 0;
        text-align: left;
    }}
    .panel-title {{
        color: #f8f9ff;
        font-weight: 700;
        font-size: 1rem;
        margin: 0 0 .2rem 0;
        padding: 0;
        line-height: 1.3;
        text-align: left;
        text-shadow: 0 1px 14px rgba(0, 0, 0, .76);
    }}
    .panel-sub {{
        color: var(--muted) !important;
        font-size: .83rem;
        margin: 0 0 .8rem 0;
        padding: 0;
        line-height: 1.45;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}
    .stat {{
        border-radius: 22px !important;
        padding: 1rem 1.15rem;
        min-height: 108px;
        text-align: left;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .stat-label {{
        color: var(--muted) !important;
        font-size: .74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: .1em;
        margin: 0;
        padding: 0;
        line-height: 1.3;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}
    .stat-value {{
        color: #fff;
        font-family: 'Space Grotesk';
        font-size: 1.85rem;
        font-weight: 700;
        margin: .22rem 0 0 0;
        padding: 0;
        line-height: 1.15;
        text-align: left;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .76);
    }}
    .stat-note {{
        color: var(--muted) !important;
        font-size: .76rem;
        margin: .18rem 0 0 0;
        padding: 0;
        line-height: 1.35;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}

    div[data-testid="stMetric"] {{
        padding: .85rem 1.05rem !important;
    }}
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        text-align: left !important;
    }}

    .disclaimer {{
        border: 1px solid var(--glass-border);
        border-left: 3px solid #ff9cb2;
        border-radius: 18px;
        background: rgba(255, 255, 255, .05);
        color: #f8f9ff;
        padding: .85rem 1.05rem;
        font-size: .83rem;
        line-height: 1.5;
        margin: .8rem 0 1.2rem;
        text-align: left;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .24);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}

    /* Liquid Glass Pill Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stDownloadButton"] > button {{
        min-height: 2.8rem;
        border-radius: 999px !important;
        border: 1px solid rgba(255, 255, 255, .42) !important;
        background: linear-gradient(100deg, rgba(255, 107, 139, .38), rgba(190, 68, 106, .34)) !important;
        color: #fff !important;
        font-weight: 700;
        font-size: .86rem;
        letter-spacing: .01em;
        padding: .55rem 1.25rem;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .42) !important;
        backdrop-filter: blur(8px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(8px) saturate(145%) !important;
        transition: transform .16s ease, filter .16s ease;
    }}
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stDownloadButton"] > button:hover {{
        filter: brightness(1.1);
        transform: translateY(-1px);
    }}

    [data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button,
    [data-testid="stSidebar"] div.stButton > button {{
        min-height: 2.35rem;
        font-size: .8rem;
        padding: .45rem .95rem;
    }}

    [data-testid="stProgressBar"] > div > div {{
        background: linear-gradient(90deg, #ff6b8b, #ffa585);
    }}

    .gauge-wrap {{
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 1.1rem 0 .45rem;
    }}
    .gauge {{
        width: 205px;
        height: 205px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: conic-gradient(#ff6b8b var(--pct), rgba(255, 255, 255, .16) 0);
        position: relative;
    }}
    .gauge:before {{
        content: "";
        position: absolute;
        inset: 13px;
        border-radius: 50%;
        background: rgba(10, 14, 28, .55);
        border: 1px solid rgba(255, 255, 255, .28);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .3);
        backdrop-filter: blur(8px);
    }}
    .gauge-inner {{
        position: relative;
        text-align: center;
    }}
    .gauge-number {{
        color: #fff;
        font-family: 'Space Grotesk';
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1.1;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .76);
    }}
    .gauge-caption {{
        color: var(--muted);
        font-size: .72rem;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-top: .32rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}

    .small-muted {{
        color: var(--muted) !important;
        font-size: .78rem;
        margin: .18rem 0;
        padding: 0;
        line-height: 1.4;
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}
    .side-download-note {{
        color: #f8f9ff !important;
        font-size: .78rem;
        line-height: 1.45;
        margin: .2rem 0 .55rem 0;
        padding: .65rem .75rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, .22);
        background: rgba(255, 255, 255, .05);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .24);
        backdrop-filter: blur(6px);
        text-align: left;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .75);
    }}
    .inner-page-head {{
        padding: .45rem 0 .9rem;
        text-align: left;
    }}

    div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div {{
        border-radius: 18px !important;
        background: rgba(12, 16, 32, .45) !important;
        border: 1px solid rgba(255, 255, 255, .26) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .28) !important;
        backdrop-filter: blur(8px) saturate(140%) !important;
        -webkit-backdrop-filter: blur(8px) saturate(140%) !important;
    }}
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {{
        color: #f8f9ff !important;
        text-align: left !important;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .74);
    }}

    button:focus-visible, input:focus-visible, select:focus-visible {{
        outline: 2px solid #ffffff !important;
        outline-offset: 2px !important;
    }}

    @media (max-width: 1050px) {{
        .hero-copy {{ max-width: 65%; }}
    }}
    @media (max-width: 760px) {{
        .hero-copy {{ max-width: 100%; }}
        .hero-layout {{ padding: 1.2rem .5rem; min-height: 220px; }}
        .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
        .orange-top-logo {{ top: 3.3rem; right: .85rem; }}
        .orange-top-logo img, .orange-top-logo svg {{ width: 48px; height: 48px; }}
    }}

    footer {{ visibility: hidden; }}
    </style>
    <div class="heartiq-fixed-bg"></div>
    {top_right_logo_html}
    """,
    unsafe_allow_html=True,
)

# ------------------------------ Inline SVG Icons ------------------------------
ICONS = {
    "user": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M4 20c1.8-3.6 5-5.5 8-5.5s6.2 1.9 8 5.5"/></svg>',
    "mail": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/></svg>',
    "phone": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1 1 .4 2 .7 2.8a2 2 0 0 1-.5 2.1L8.1 9.9a16 16 0 0 0 6 6l1.3-1.2a2 2 0 0 1 2.1-.5c.9.3 1.8.6 2.8.7a2 2 0 0 1 1.7 2z"/></svg>',
    "sex": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="10" cy="14" r="5"/><path d="M14 10l6-6M15 4h5v5"/></svg>',
    "heart": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 21s-7-4.5-9-9a5.2 5.2 0 0 1 9-4.5A5.2 5.2 0 0 1 21 12c-2 4.5-9 9-9 9z"/></svg>',
    "pulse": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12h4l3-7 4 14 3-7h4"/></svg>',
    "drop": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3s6 6.2 6 10.5a6 6 0 0 1-12 0C6 9.2 12 3 12 3z"/></svg>',
    "sugar": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="4"/><path d="M9 12h6M12 9v6"/></svg>',
    "ecg": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M6 12h3l2-4 2 8 2-4h3"/></svg>',
    "bolt": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2L4 14h7l-1 8 9-12h-7l1-8z"/></svg>',
    "trend": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17l6-6 4 4 8-8"/><path d="M14 7h7v7"/></svg>',
    "vessels": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6l7-3z"/></svg>',
    "patient_header": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="9" cy="8" r="4"/><path d="M2 20c1.5-3.4 4.3-5 7-5s5.5 1.6 7 5"/><path d="M17 8h5M19.5 5.5v5"/></svg>',
}


def field_label(icon_key: str, text: str, ref_hint: str | None = None):
    cue_html = f'<span class="ref-cue">{ref_hint}</span>' if ref_hint else ""
    st.markdown(
        f'<div class="field-label"><span class="field-label-left">{ICONS[icon_key]}<span>{text}</span></span>{cue_html}</div>',
        unsafe_allow_html=True,
    )


# ------------------------------ Validation & Privacy Helpers ------------------------------
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_PATTERN = re.compile(r"^\+?[0-9\s\-().]{7,20}$")


def validate_contact_inputs(gmail_raw: str, phone_raw: str) -> list[str]:
    warnings = []
    g = gmail_raw.strip()
    p = phone_raw.strip()
    if g and not EMAIL_PATTERN.match(g):
        warnings.append("Gmail ID format looks invalid (expected e.g. name@gmail.com).")
    if p:
        digits_only = re.sub(r"\D", "", p)
        if not PHONE_PATTERN.match(p) or not (7 <= len(digits_only) <= 15):
            warnings.append("Phone Number should contain 7 to 15 digits (e.g. +91 98765 43210).")
    return warnings


def mask_email(email: str) -> str:
    if not email or email == "Not provided" or "@" not in email:
        return "[Masked]"
    local, domain = email.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else local[:1]
    return f"{prefix}***@{domain}"


def mask_phone(phone: str) -> str:
    if not phone or phone == "Not provided":
        return "[Masked]"
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 4:
        return "[Masked]"
    return f"***-***-{digits[-4:]}"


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


def _resolve_class_indices(domain, num_probs: int, invert: bool = True) -> tuple[int, int]:
    """
    Ensure Target Class (1) = heart disease / risk present,
    and Non-Target Class (0) = no disease / no risk.
    """
    if num_probs <= 1:
        return 0, 0

    risk_idx, no_risk_idx = (1, 0) if num_probs >= 2 else (0, 0)
    class_var = getattr(domain, "class_var", None)
    if class_var is not None and getattr(class_var, "is_discrete", False):
        values = [str(v).strip() for v in class_var.values]
        lower_values = [v.lower() for v in values]

        if "1" in values:
            risk_idx = values.index("1")
            no_risk_idx = values.index("0") if "0" in values else (1 - risk_idx if num_probs == 2 else 0)
        else:
            risk_tokens = ("disease", "risk", "present", "positive", "yes", "true", "heart")
            healthy_tokens = ("no disease", "normal", "healthy", "absent", "negative", "no", "false", "none")

            found_risk = None
            found_healthy = None
            for idx, lv in enumerate(lower_values):
                if any(tok in lv for tok in healthy_tokens) and not lv.startswith(("disease", "risk", "yes", "true", "present")):
                    if found_healthy is None:
                        found_healthy = idx
                if any(tok in lv for tok in risk_tokens) and not lv.startswith(("no ", "non", "absent", "normal", "healthy", "false")):
                    if found_risk is None:
                        found_risk = idx

            if found_risk is not None:
                risk_idx = found_risk
                no_risk_idx = found_healthy if found_healthy is not None else (1 - risk_idx if num_probs == 2 else 0)
            elif found_healthy is not None and num_probs == 2:
                no_risk_idx = found_healthy
                risk_idx = 1 - found_healthy

    if invert and num_probs == 2:
        risk_idx, no_risk_idx = no_risk_idx, risk_idx

    return risk_idx, no_risk_idx


def predict_heart_disease_prob(orange_model, values_map: dict, invert: bool | None = None):
    if orange_model is None:
        raise ValueError("Model is not loaded. Ensure heart_model.pkcls exists in the app directory.")

    if invert is None:
        invert = bool(st.session_state.get("invert_class_mapping", True))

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
    probs = np.asarray(orange_model(table[0], orange_model.Probs), dtype=float).ravel()
    if len(probs) == 0:
        raise ValueError("Model returned empty probability output.")

    probs = np.where(np.isfinite(probs) & (probs >= 0.0), probs, 0.0)
    total_p = float(np.sum(probs))
    if total_p > 0:
        probs = probs / total_p
    else:
        probs = np.full(len(probs), 1.0 / len(probs), dtype=float)

    risk_idx, no_risk_idx = _resolve_class_indices(domain, len(probs), invert=invert)
    risk_prob = float(min(max(probs[risk_idx], 0.0), 1.0))

    if len(probs) == 2 and no_risk_idx != risk_idx:
        no_risk_prob = float(min(max(probs[no_risk_idx], 0.0), 1.0))
        pair_sum = risk_prob + no_risk_prob
        if pair_sum > 0:
            risk_prob = risk_prob / pair_sum
            no_risk_prob = no_risk_prob / pair_sum
        else:
            no_risk_prob = 1.0 - risk_prob
    else:
        no_risk_prob = 1.0 - risk_prob

    return risk_prob, no_risk_prob, probs.tolist(), risk_idx, row


def compute_feature_contributions(orange_model, mapped_row: list) -> list[dict] | None:
    if orange_model is None or not hasattr(orange_model, "domain"):
        return None
    attrs = list(orange_model.domain.attributes)
    if len(attrs) != len(mapped_row):
        return None

    coeffs = None
    for attr_name in ("coefficients", "coef_", "weights"):
        candidate = getattr(orange_model, attr_name, None)
        if candidate is not None:
            arr = np.asarray(candidate, dtype=float).ravel()
            if len(arr) == len(attrs):
                coeffs = arr
                break
            if len(arr) == len(attrs) + 1:
                coeffs = arr[1:]
                break

    if coeffs is None and hasattr(orange_model, "skl_model"):
        skl = getattr(orange_model, "skl_model", None)
        if skl is not None and hasattr(skl, "coef_"):
            arr = np.asarray(skl.coef_, dtype=float).ravel()
            if len(arr) == len(attrs):
                coeffs = arr

    if coeffs is None:
        return None

    items = []
    for attr, raw_x, w in zip(attrs, mapped_row, coeffs):
        x_val = 0.0 if (raw_x is None or not np.isfinite(float(raw_x))) else float(raw_x)
        w_val = 0.0 if not np.isfinite(float(w)) else float(w)
        contrib = w_val * x_val
        items.append({
            "Feature": attr.name,
            "Input": round(x_val, 3),
            "Weight": round(w_val, 4),
            "Contribution": round(contrib, 4),
        })
    items.sort(key=lambda d: abs(d["Contribution"]), reverse=True)
    return items


def render_feature_contribution_chart(orange_model, mapped_row: list):
    contribs = compute_feature_contributions(orange_model, mapped_row)
    st.markdown(
        '<div class="panel"><div class="panel-title">Feature contribution breakdown</div>'
        '<div class="panel-sub">Shows how each mapped attribute pushes risk log-odds up (+) or down (-) for this profile.</div>',
        unsafe_allow_html=True,
    )
    if not contribs:
        st.info(
            "Linear coefficient weights were not directly exposed by this Orange model object. "
            "Expand **Inspect mapped input vector and calculation** below to review the mapped feature vector and log-odds."
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    df_c = pd.DataFrame(contribs).iloc[:8].iloc[::-1]
    colors = ["#ff6b8b" if v >= 0 else "#67d4ff" for v in df_c["Contribution"]]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.barh(df_c["Feature"], df_c["Contribution"], color=colors, height=0.58)
    ax.axvline(0, color=(1.0, 1.0, 1.0, 0.45), linewidth=1)
    ax.tick_params(colors="#f8f9ff", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color((1.0, 1.0, 1.0, 0.25))
    ax.set_xlabel("Log-Odds Contribution (weight × mapped value)", color="#e6e9f7", fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.dataframe(pd.DataFrame(contribs), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def build_summary_exports(result: dict, mask_contact: bool = False) -> tuple[str, str, str, str]:
    subject_label = result.get("user_name") or "Anonymous User"
    raw_gmail = result.get("gmail_id") or "Not provided"
    raw_phone = result.get("phone_number") or "Not provided"

    gmail_id = mask_email(raw_gmail) if mask_contact else raw_gmail
    phone_number = mask_phone(raw_phone) if mask_contact else raw_phone

    prob = float(result["prob"])
    neg_prob = float(result["neg_prob"])
    p = min(max(prob, 1e-12), 1 - 1e-12)
    logit = math.log(p / (1 - p))
    generated_at = result.get("timestamp") or datetime.now().isoformat(timespec="seconds")
    slug = re.sub(r"[^a-z0-9]+", "_", subject_label.lower()).strip("_") or "user"

    payload = {
        "app": "HeartIQ | Cardiovascular Risk Analytics",
        "disclaimer": "Educational demonstration only. Not a clinical diagnosis or personal medical advice.",
        "generated_at": generated_at,
        "contact_masked": mask_contact,
        "patient_details": {
            "user_name": subject_label,
            "gmail_id": gmail_id,
            "phone_number": phone_number,
        },
        "probabilities": {
            "target_class_1_risk_present": round(prob, 6),
            "target_class_1_risk_present_percent": round(prob * 100, 2),
            "non_target_class_0_no_disease": round(neg_prob, 6),
            "non_target_class_0_no_disease_percent": round(neg_prob * 100, 2),
        },
        "logit": round(logit, 6),
        "raw_probs": [round(float(x), 6) for x in result.get("raw_probs", [])],
        "clinical_inputs": result.get("values", {}),
        "mapped_orange_vector": result.get("mapped_row", []),
    }
    json_str = json.dumps(payload, indent=2)

    lines = [
        "============================================================",
        "HeartIQ | Cardiovascular Risk Analytics — Prediction Summary",
        "============================================================",
        f"Generated At                  : {generated_at}",
        f"User Name                     : {subject_label}",
        f"Gmail ID                      : {gmail_id}",
        f"Phone Number                  : {phone_number}",
        f"Target Class (1) [Risk]       : {prob * 100:.2f}%",
        f"Non-Target Class (0) [No Risk]: {neg_prob * 100:.2f}%",
        f"Log-Odds (Logit)              : {logit:.5f}",
        "",
        "Submitted Clinical Inputs:",
        "------------------------------------------------------------",
    ]
    for k, v in result.get("values", {}).items():
        lines.append(f"  {k:<12}: {v}")
    lines.extend([
        "",
        "Mapped Orange Vector:",
        f"  {result.get('mapped_row', [])}",
        "",
        "Disclaimer: Educational demonstration only. Not a clinical diagnosis.",
        "============================================================",
    ])
    txt_str = "\n".join(lines)

    rows_html = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in result.get("values", {}).items()
    )
    html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>HeartIQ Report — {html.escape(subject_label)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #161b2c; margin: 36px; line-height: 1.5; }}
  .header {{ border-bottom: 2px solid #ff6b8b; padding-bottom: 14px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; }}
  .brand {{ font-size: 24px; font-weight: 800; color: #161b2c; }}
  .brand span {{ color: #e84c70; }}
  .meta {{ font-size: 12px; color: #5b647c; text-align: right; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 18px 0; }}
  .card {{ border: 1px solid #e1e6f2; border-radius: 12px; padding: 14px 16px; background: #fafbfe; }}
  .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: #64708a; font-weight: 700; }}
  .val {{ font-size: 22px; font-weight: 800; color: #161b2c; margin-top: 4px; }}
  .patient-box {{ border: 1px solid #e1e6f2; border-radius: 12px; padding: 14px 16px; margin-bottom: 18px; background: #fff; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e9edf5; padding: 8px 10px; text-align: left; }}
  th {{ background: #f4f6fb; font-weight: 700; }}
  .note {{ margin-top: 22px; padding: 12px 14px; border-left: 4px solid #ff6b8b; background: #fff5f7; font-size: 12px; color: #4a232d; }}
  @media print {{ body {{ margin: 18px; }} }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="brand">Heart<span>IQ</span> — Cardiovascular Risk Analytics</div>
      <div style="font-size:13px;color:#5b647c;">Orange Data Mining Model Output Summary</div>
    </div>
    <div class="meta">Generated: {html.escape(generated_at)}</div>
  </div>
  <div class="patient-box">
    <strong>User Name:</strong> {html.escape(subject_label)} &nbsp;|&nbsp;
    <strong>Gmail ID:</strong> {html.escape(gmail_id)} &nbsp;|&nbsp;
    <strong>Phone:</strong> {html.escape(phone_number)}
  </div>
  <div class="grid">
    <div class="card"><div class="label">Target Class (1) — Risk Present</div><div class="val">{prob * 100:.2f}%</div></div>
    <div class="card"><div class="label">Non-Target Class (0) — No Disease</div><div class="val">{neg_prob * 100:.2f}%</div></div>
    <div class="card"><div class="label">Log-Odds (Logit)</div><div class="val">{logit:.5f}</div></div>
  </div>
  <h3>Submitted Clinical Attributes</h3>
  <table>
    <thead><tr><th>Attribute</th><th>Submitted Value</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="note">
    <strong>Educational Disclaimer:</strong> This report reflects statistical class probabilities from a machine learning demonstration model and is not a clinical diagnosis or personal medical advice. Print or save as PDF via your browser (Ctrl/Cmd + P).
  </div>
</body>
</html>"""

    return txt_str, json_str, html_report, f"heartiq_summary_{slug}"


def render_download_actions(result: dict, key_prefix: str):
    mask_contact = st.checkbox(
        "Mask Gmail ID & Phone Number in exported files",
        value=st.session_state.get("mask_contact_export", False),
        key=f"{key_prefix}_mask_chk",
    )
    st.session_state["mask_contact_export"] = mask_contact

    txt_str, json_str, html_report, file_stem = build_summary_exports(result, mask_contact=mask_contact)
    d1, d2, d3 = st.columns(3, gap="small")
    with d1:
        st.download_button(
            label="Download TXT",
            data=txt_str,
            file_name=f"{file_stem}.txt",
            mime="text/plain",
            key=f"{key_prefix}_txt",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name=f"{file_stem}.json",
            mime="application/json",
            key=f"{key_prefix}_json",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            label="Printable Report (HTML)",
            data=html_report,
            file_name=f"{file_stem}_report.html",
            mime="text/html",
            key=f"{key_prefix}_html",
            use_container_width=True,
        )


def apply_sample_profile(profile_name: str):
    preset = SAMPLE_PROFILES[profile_name]
    st.session_state["user_name"] = preset["user_name"]
    st.session_state["gmail_id"] = preset.get("gmail_id", "")
    st.session_state["phone_number"] = preset.get("phone_number", "")
    st.session_state["form_inputs"] = {
        k: v for k, v in preset.items() if k not in ("user_name", "gmail_id", "phone_number")
    }
    st.session_state["form_seed"] += 1


def recompute_result_with_mapping(model, result: dict, invert: bool) -> dict:
    updated = dict(result)
    if model is not None and "values" in result:
        try:
            prob, neg_prob, raw_probs, pos_idx, mapped_row = predict_heart_disease_prob(
                model, result["values"], invert=invert
            )
            updated["prob"] = prob
            updated["neg_prob"] = neg_prob
            updated["raw_probs"] = raw_probs
            updated["mapped_row"] = mapped_row
            return updated
        except Exception:
            pass
    updated["prob"] = float(result.get("neg_prob", 1.0 - float(result["prob"])))
    updated["neg_prob"] = float(1.0 - updated["prob"])
    return updated


def render_patient_assessment(model, form_key: str = "patient_profile_form", standalone: bool = False):
    if standalone:
        st.markdown('<div class="eyebrow">WORKSPACE / PATIENT ASSESSMENT</div>', unsafe_allow_html=True)
        st.title("Patient profile")
        st.markdown(
            '<div class="panel-sub">Enter the patient details and 13 attributes expected by the trained model, or load a sample preset.</div>',
            unsafe_allow_html=True,
        )

    preset_cols = st.columns([1.1, 1, 1, 1], gap="small")
    with preset_cols[0]:
        st.markdown('<div class="small-muted" style="padding-top:.55rem;"><b>Quick Presets:</b></div>', unsafe_allow_html=True)
    with preset_cols[1]:
        if st.button("Low-Risk Sample", key=f"preset_low_{form_key}", use_container_width=True):
            apply_sample_profile("Low-Risk Sample")
            st.rerun()
    with preset_cols[2]:
        if st.button("Moderate-Risk Sample", key=f"preset_mod_{form_key}", use_container_width=True):
            apply_sample_profile("Moderate-Risk Sample")
            st.rerun()
    with preset_cols[3]:
        if st.button("High-Risk Sample", key=f"preset_high_{form_key}", use_container_width=True):
            apply_sample_profile("High-Risk Sample")
            st.rerun()

    st.write("")

    fi = st.session_state.get("form_inputs", DEFAULT_CLINICAL_VALUES)
    seed = st.session_state.get("form_seed", 0)

    with st.form(form_key):
        st.markdown(
            f"""
            <div class="form-card-header">
              <div class="form-card-icon">{ICONS["patient_header"]}</div>
              <div>
                <div class="form-card-title">Patient Input</div>
                <div class="form-card-sub">Enter the user contact details and patient clinical parameters below</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        field_label("user", "User Name")
        user_name = st.text_input(
            "User Name",
            value=st.session_state.get("user_name", ""),
            placeholder="Enter user name... (e.g. Alex Morgan)",
            key=f"name_{form_key}_{seed}",
            label_visibility="collapsed",
        )

        contact_c1, contact_c2 = st.columns(2, gap="medium")
        with contact_c1:
            field_label("mail", "Gmail ID")
            gmail_id = st.text_input(
                "Gmail ID",
                value=st.session_state.get("gmail_id", ""),
                placeholder="Enter Gmail ID... (e.g. alex.morgan@gmail.com)",
                key=f"gmail_{form_key}_{seed}",
                label_visibility="collapsed",
            )
        with contact_c2:
            field_label("phone", "Phone Number")
            phone_number = st.text_input(
                "Phone Number",
                value=st.session_state.get("phone_number", ""),
                placeholder="Enter phone number... (e.g. +91 98765 43210)",
                key=f"phone_{form_key}_{seed}",
                label_visibility="collapsed",
            )

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            field_label("user", "Age (Years)", "Dataset: 29–77")
            age = st.number_input(
                "Age (Years)",
                min_value=1,
                max_value=120,
                value=int(round(float(fi.get("age", 54)))),
                step=1,
                key=f"age_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("heart", "Chest Pain Type (0-3)")
            cp = st.selectbox(
                "Chest Pain Type (0-3)",
                [0, 1, 2, 3],
                index=int(fi.get("cp", 0)),
                format_func=lambda x: {
                    0: "0 — Typical angina",
                    1: "1 — Atypical angina",
                    2: "2 — Non-anginal pain",
                    3: "3 — Asymptomatic",
                }[x],
                key=f"cp_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("drop", "Serum Cholesterol", "Typical: less than 200 mg/dl")
            chol = st.number_input(
                "Serum Cholesterol",
                min_value=80,
                max_value=700,
                value=int(round(float(fi.get("chol", 240)))),
                step=1,
                key=f"chol_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("ecg", "Resting ECG (0-2)")
            restecg = st.selectbox(
                "Resting ECG (0-2)",
                [0, 1, 2],
                index=int(fi.get("restecg", 0)),
                format_func=lambda x: {
                    0: "0 — Normal",
                    1: "1 — ST-T wave abnormality",
                    2: "2 — Left ventricular hypertrophy",
                }[x],
                key=f"restecg_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("bolt", "Exercise Induced Angina")
            exang = st.selectbox(
                "Exercise Induced Angina",
                [0, 1],
                index=int(fi.get("exang", 0)),
                format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
                key=f"exang_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("trend", "Slope of Peak Exercise ST")
            slope = st.selectbox(
                "Slope of Peak Exercise ST",
                [0, 1, 2],
                index=int(fi.get("slope", 0)),
                format_func=lambda x: {
                    0: "0 — Upsloping",
                    1: "1 — Flat",
                    2: "2 — Downsloping",
                }[x],
                key=f"slope_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("shield", "Thalassemia (0-3)")
            thal = st.selectbox(
                "Thalassemia (0-3)",
                [0, 1, 2, 3],
                index=int(fi.get("thal", 2)),
                format_func=lambda x: {
                    0: "0 — Null / code 0",
                    1: "1 — Fixed defect",
                    2: "2 — Normal",
                    3: "3 — Reversible defect",
                }[x],
                key=f"thal_{form_key}_{seed}",
                label_visibility="collapsed",
            )

        with col2:
            field_label("sex", "Sex (0=F, 1=M)")
            sex = st.selectbox(
                "Sex (0=F, 1=M)",
                [0, 1],
                index=int(fi.get("sex", 1)),
                format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
                key=f"sex_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("pulse", "Resting Blood Pressure", "Typical: ~120 mmHg")
            trestbps = st.number_input(
                "Resting Blood Pressure",
                min_value=50,
                max_value=260,
                value=int(round(float(fi.get("trestbps", 130)))),
                step=1,
                key=f"trestbps_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("sugar", "Fasting Blood Sugar > 120")
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120",
                [0, 1],
                index=int(fi.get("fbs", 0)),
                format_func=lambda x: "0 — No (<= 120 mg/dl)" if x == 0 else "1 — Yes (> 120 mg/dl)",
                key=f"fbs_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("heart", "Max Heart Rate", "Dataset: 71–202 bpm")
            thalach = st.number_input(
                "Max Heart Rate",
                min_value=40,
                max_value=250,
                value=int(round(float(fi.get("thalach", 150)))),
                step=1,
                key=f"thalach_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("trend", "ST Depression (Oldpeak)", "Typical: 0.0–2.0")
            oldpeak = st.number_input(
                "ST Depression (Oldpeak)",
                min_value=0.0,
                max_value=10.0,
                value=float(fi.get("oldpeak", 1.0)),
                step=0.1,
                key=f"oldpeak_{form_key}_{seed}",
                label_visibility="collapsed",
            )

            field_label("vessels", "Major Vessels (0-3)")
            ca = st.selectbox(
                "Major Vessels (0-3)",
                [0, 1, 2, 3, 4],
                index=int(fi.get("ca", 0)),
                key=f"ca_{form_key}_{seed}",
                label_visibility="collapsed",
            )

        st.write("")
        submitted = st.form_submit_button("Predict Risk", use_container_width=True)

    if submitted:
        contact_warnings = validate_contact_inputs(gmail_id or "", phone_number or "")
        for w_msg in contact_warnings:
            st.warning(w_msg)

        clean_name = user_name.strip() if user_name and user_name.strip() else "Anonymous User"
        clean_gmail = gmail_id.strip() if gmail_id and gmail_id.strip() else "Not provided"
        clean_phone = phone_number.strip() if phone_number and phone_number.strip() else "Not provided"

        st.session_state["user_name"] = clean_name
        st.session_state["gmail_id"] = gmail_id.strip() if gmail_id else ""
        st.session_state["phone_number"] = phone_number.strip() if phone_number else ""

        values = {
            "age": float(age if age is not None else 54),
            "sex": float(sex),
            "cp": float(cp),
            "trestbps": float(trestbps if trestbps is not None else 130),
            "chol": float(chol if chol is not None else 240),
            "fbs": float(fbs),
            "restecg": float(restecg),
            "thalach": float(thalach if thalach is not None else 150),
            "exang": float(exang),
            "oldpeak": float(oldpeak if oldpeak is not None else 1.0),
            "slope": float(slope),
            "ca": float(ca),
            "thal": float(thal),
        }
        st.session_state["form_inputs"] = dict(values)
        try:
            prob, neg_prob, raw_probs, pos_idx, mapped_row = predict_heart_disease_prob(model, values)
            record = {
                "user_name": clean_name,
                "gmail_id": clean_gmail,
                "phone_number": clean_phone,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "prob": prob,
                "neg_prob": neg_prob,
                "raw_probs": raw_probs,
                "mapped_row": mapped_row,
                "values": values,
            }
            st.session_state["last_prediction"] = record
            st.session_state["prediction_history"].insert(0, record)
            st.session_state["prediction_history"] = st.session_state["prediction_history"][:15]
            st.success(f"Model inference completed for {clean_name}.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        pct = float(result["prob"]) * 100.0
        neg_pct = float(result["neg_prob"]) * 100.0
        subject_label = result.get("user_name") or "Anonymous User"
        subject_gmail = result.get("gmail_id") or "Not provided"
        subject_phone = result.get("phone_number") or "Not provided"
        st.markdown(f"### Latest model output — {html.escape(subject_label)}")
        g1, g2 = st.columns([1, 1.35], gap="medium")
        with g1:
            st.markdown(
                f'<div class="panel"><div class="panel-title">Target class (1) — Risk probability</div>'
                f'<div class="panel-sub">Profile: {html.escape(subject_label)} · {html.escape(subject_gmail)} · {html.escape(subject_phone)}</div>'
                f'<div class="gauge-wrap"><div class="gauge" style="--pct:{pct:.2f}%">'
                f'<div class="gauge-inner"><div class="gauge-number">{pct:.1f}%</div>'
                f'<div class="gauge-caption">Target class 1 (Risk)</div></div></div></div>'
                f'<div class="small-muted" style="text-align:center">Target Class 1 = Disease/Risk · Non-Target Class 0 = No Disease</div></div>',
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                f'<div class="panel"><div class="panel-title">Probability comparison</div>'
                f'<div class="panel-sub">Profile: {html.escape(subject_label)} · {html.escape(subject_gmail)} · {html.escape(subject_phone)}</div>',
                unsafe_allow_html=True,
            )
            st.metric("Target class (1) — Heart disease / risk present", f"{pct:.1f}%")
            st.progress(min(max(float(result["prob"]), 0.0), 1.0))
            st.metric("Non-target class (0) — No heart disease / no risk", f"{neg_pct:.1f}%")
            st.progress(min(max(float(result["neg_prob"]), 0.0), 1.0))
            st.markdown("</div>", unsafe_allow_html=True)

        render_download_actions(result, key_prefix=f"dl_{form_key}")
        st.write("")
        render_feature_contribution_chart(model, result.get("mapped_row", []))
        st.caption(
            "Target Class (1) represents heart disease / risk present; Non-Target Class (0) represents no heart disease. "
            "Educational demonstration only; not a clinical diagnosis."
        )
        with st.expander("Inspect mapped input vector and calculation"):
            st.write(f"**User name:** `{subject_label}`")
            st.write(f"**Gmail ID:** `{subject_gmail}`")
            st.write(f"**Phone number:** `{subject_phone}`")
            st.write(f"**Raw model probabilities:** `{result.get('raw_probs', [])}`")
            st.write("**Mapped input vector (Orange feature order):**")
            st.code(str(result["mapped_row"]))
            p = min(max(float(result["prob"]), 1e-12), 1 - 1e-12)
            logit = math.log(p / (1 - p))
            sigmoid = 1 / (1 + math.exp(-logit))
            st.write(f"Log-odds / logit: `{logit:.5f}`")
            st.write(f"Sigmoid check: `{sigmoid:.6f}`")


# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><span>♡</span> Heart<span>IQ</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-caption">Cardiovascular Risk Analytics</div>', unsafe_allow_html=True)
    if st.session_state.get("user_name"):
        st.markdown(f'<div class="small-muted">Active user: <b>{html.escape(st.session_state["user_name"])}</b></div>', unsafe_allow_html=True)
    if st.session_state.get("gmail_id"):
        st.markdown(f'<div class="small-muted">Gmail: <b>{html.escape(st.session_state["gmail_id"])}</b></div>', unsafe_allow_html=True)
    if st.session_state.get("phone_number"):
        st.markdown(f'<div class="small-muted">Phone: <b>{html.escape(st.session_state["phone_number"])}</b></div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Patient assessment", "Prediction analytics", "Model information"],
        key="active_page",
        label_visibility="visible",
    )
    st.write("")
    st.markdown("---")
    st.markdown("**CLASS POLARITY CHECK**")
    prev_invert = bool(st.session_state.get("invert_class_mapping", True))
    new_invert = st.checkbox(
        "Flip Target (1) / Non-Target (0) index",
        value=prev_invert,
        key="invert_class_mapping_chk",
        help="Enabled by default so Target Class (1) = Risk and Non-Target Class (0) = No Disease.",
    )
    if new_invert != prev_invert:
        st.session_state["invert_class_mapping"] = new_invert
        model_ref = load_model(MODEL_PATH)
        if st.session_state.get("last_prediction"):
            st.session_state["last_prediction"] = recompute_result_with_mapping(
                model_ref, st.session_state["last_prediction"], new_invert
            )
        if st.session_state.get("prediction_history"):
            st.session_state["prediction_history"] = [
                recompute_result_with_mapping(model_ref, item, new_invert)
                for item in st.session_state["prediction_history"]
            ]
        st.rerun()

    st.write("")
    st.markdown("---")
    st.markdown("**EXPORT SUMMARY**")
    sidebar_result = st.session_state.get("last_prediction")
    if sidebar_result:
        side_user = sidebar_result.get("user_name") or "Anonymous User"
        side_pct = float(sidebar_result["prob"]) * 100
        st.markdown(
            f'<div class="side-download-note">Download latest prediction summary for <b>{html.escape(side_user)}</b> '
            f'(Target Class 1 Risk: <b>{side_pct:.1f}%</b>) as TXT, JSON, or printable HTML.</div>',
            unsafe_allow_html=True,
        )
        render_download_actions(sidebar_result, key_prefix="dl_sidebar")
    else:
        st.markdown(
            '<div class="side-download-note">Run a prediction to enable TXT, JSON, or printable report download here.</div>',
            unsafe_allow_html=True,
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
    st.markdown('<div class="small-muted">AI for a Healthier Tomorrow</div>', unsafe_allow_html=True)

# ------------------------------ Header ------------------------------
if page == "Overview":
    st.markdown(
        """
        <section class="hero-layout">
          <div class="hero-copy">
            <div class="hero-kicker">CARDIOVASCULAR RISK ANALYTICS</div>
            <h1>Your Heart.<br><span>Our Analysis.</span></h1>
            <p>Advanced Machine Learning for<br>Cardiovascular Risk Prediction</p>
            <div class="hero-note">AI FOR A HEALTHIER TOMORROW</div>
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
    main_col, info_col = st.columns([2.35, 0.95], gap="medium")
    with main_col:
        render_patient_assessment(model, form_key="overview_patient_form", standalone=False)
    with info_col:
        st.markdown(
            """
            <div class="side-glass-card">
              <div class="side-card-title">ⓘ About This Project</div>
              <p>A machine learning model that predicts the risk of heart disease using clinical parameters, built with Orange Data Mining.</p>
              <div class="side-card-foot">Educational project · Model demonstration</div>
            </div>
            <div class="side-glass-card">
              <div class="side-card-title">★ Key Highlights</div>
              <ul>
                <li>Logistic Regression Model</li>
                <li>Interactive Dashboard</li>
                <li>Detailed Analysis</li>
                <li>Educational Purpose</li>
              </ul>
            </div>
            <div class="side-glass-card warning">
              <div class="side-card-title">⚠ Disclaimer</div>
              <p>This is an educational demonstration and not a clinical diagnosis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open full assessment", use_container_width=True):
            st.session_state["go_to_assessment"] = True
            st.rerun()

# ------------------------------ Patient assessment ------------------------------
elif page == "Patient assessment":
    render_patient_assessment(model, form_key="full_patient_form", standalone=True)

# ------------------------------ Prediction analytics ------------------------------
elif page == "Prediction analytics":
    st.markdown('<div class="eyebrow">WORKSPACE / PREDICTION ANALYTICS</div>', unsafe_allow_html=True)
    st.title("Prediction analytics")
    st.markdown(
        '<div class="panel-sub">Inspect the latest model run, test What-If adjustments, compare session history, or score batch CSV files.</div>',
        unsafe_allow_html=True,
    )

    result = st.session_state.get("last_prediction")
    if not result:
        st.info("No prediction run yet. Submit a profile in **Patient assessment** or **Overview** first.")
        if st.button("Go to Patient assessment"):
            st.session_state["go_to_assessment"] = True
            st.rerun()
    else:
        subject_label = result.get("user_name") or "Anonymous User"
        subject_gmail = result.get("gmail_id") or "Not provided"
        subject_phone = result.get("phone_number") or "Not provided"
        prob = float(result["prob"])
        neg_prob = float(result["neg_prob"])
        p = min(max(prob, 1e-12), 1 - 1e-12)
        logit = math.log(p / (1 - p))

        st.markdown(
            f'<div class="panel-sub">Latest assessment for <b>{html.escape(subject_label)}</b> '
            f'({html.escape(subject_gmail)} · {html.escape(subject_phone)})</div>',
            unsafe_allow_html=True,
        )
        render_download_actions(result, key_prefix="dl_analytics")
        st.write("")

        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            st.markdown(
                f'<div class="stat"><div class="stat-label">Target Class (1) — Risk</div>'
                f'<div class="stat-value">{prob * 100:.1f}%</div>'
                f'<div class="stat-note">Heart disease / risk present</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="stat"><div class="stat-label">Non-Target Class (0) — No Risk</div>'
                f'<div class="stat-value">{neg_prob * 100:.1f}%</div>'
                f'<div class="stat-note">No heart disease / no risk</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="stat"><div class="stat-label">Log-Odds (Logit)</div>'
                f'<div class="stat-value">{logit:.3f}</div>'
                f'<div class="stat-note">ln(p / (1 - p))</div></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown(
            '<div class="panel"><div class="panel-title">Interactive What-If simulator</div>'
            '<div class="panel-sub">Adjust key modifiable clinical inputs to preview real-time shifts in Target Class (1) risk probability.</div>',
            unsafe_allow_html=True,
        )
        base_vals = dict(result["values"])
        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            sim_bp = st.slider(
                "Resting Blood Pressure (trestbps)",
                80,
                220,
                int(round(base_vals.get("trestbps", 130))),
                key="sim_trestbps",
            )
        with s2:
            sim_chol = st.slider(
                "Serum Cholesterol (chol)",
                100,
                500,
                int(round(base_vals.get("chol", 240))),
                key="sim_chol",
            )
        with s3:
            sim_hr = st.slider(
                "Max Heart Rate (thalach)",
                60,
                220,
                int(round(base_vals.get("thalach", 150))),
                key="sim_thalach",
            )

        sim_vals = dict(base_vals)
        sim_vals["trestbps"] = float(sim_bp)
        sim_vals["chol"] = float(sim_chol)
        sim_vals["thalach"] = float(sim_hr)

        if model is not None:
            try:
                sim_prob, sim_neg_prob, _, _, _ = predict_heart_disease_prob(model, sim_vals)
                delta_pct = (sim_prob - prob) * 100
                st.metric(
                    "Simulated Target Class (1) Risk Probability",
                    f"{sim_prob * 100:.1f}%",
                    delta=f"{delta_pct:+.1f}% vs baseline",
                )
            except Exception as exc:
                st.warning(f"Simulation unavailable: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        render_feature_contribution_chart(model, result.get("mapped_row", []))

        st.write("")
        st.markdown('<div class="panel"><div class="panel-title">Submitted clinical inputs</div>', unsafe_allow_html=True)
        st.dataframe(
            [
                {"Attribute": "User Name", "Value": subject_label},
                {"Attribute": "Gmail ID", "Value": subject_gmail},
                {"Attribute": "Phone Number", "Value": subject_phone},
            ]
            + [{"Attribute": k, "Value": v} for k, v in result["values"].items()],
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        history = st.session_state.get("prediction_history", [])
        if history:
            st.write("")
            st.markdown(
                '<div class="panel"><div class="panel-title">Session prediction history</div>'
                '<div class="panel-sub">Recent runs in this session for quick side-by-side comparison.</div>',
                unsafe_allow_html=True,
            )
            hist_rows = [
                {
                    "Time": h["timestamp"],
                    "User Name": h["user_name"],
                    "Gmail ID": h["gmail_id"],
                    "Phone": h["phone_number"],
                    "Target Class 1 Risk (%)": round(float(h["prob"]) * 100, 2),
                    "Non-Target Class 0 No Risk (%)": round(float(h["neg_prob"]) * 100, 2),
                    "Age": int(h["values"]["age"]),
                    "BP": int(h["values"]["trestbps"]),
                    "Chol": int(h["values"]["chol"]),
                }
                for h in history
            ]
            st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)
            if st.button("Clear session history", key="clear_history_btn"):
                st.session_state["prediction_history"] = []
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown(
        '<div class="panel"><div class="panel-title">Batch CSV prediction</div>'
        '<div class="panel-sub">Upload a CSV with clinical columns (<code>age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal</code>) to score multiple rows at once.</div>',
        unsafe_allow_html=True,
    )
    uploaded_csv = st.file_uploader("Upload patient CSV", type=["csv"], key="batch_csv_uploader")
    if uploaded_csv is not None:
        if model is None:
            st.error("Model is not loaded, so batch CSV prediction cannot run.")
        else:
            try:
                batch_df = pd.read_csv(uploaded_csv)
                scored_rows = []
                for idx, row_series in batch_df.iterrows():
                    row_dict = {str(k): v for k, v in row_series.to_dict().items()}
                    try:
                        b_prob, b_neg, _, _, _ = predict_heart_disease_prob(model, row_dict)
                        scored_rows.append({
                            **row_dict,
                            "target_class_1_risk_prob": round(b_prob, 6),
                            "target_class_1_risk_pct": round(b_prob * 100, 2),
                            "non_target_class_0_no_risk_pct": round(b_neg * 100, 2),
                        })
                    except Exception as row_err:
                        scored_rows.append({
                            **row_dict,
                            "target_class_1_risk_prob": None,
                            "target_class_1_risk_pct": None,
                            "non_target_class_0_no_risk_pct": None,
                            "error": str(row_err),
                        })
                scored_df = pd.DataFrame(scored_rows)
                st.dataframe(scored_df, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download Scored Batch CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="heartiq_batch_predictions.csv",
                    mime="text/csv",
                    key="dl_batch_csv",
                )
            except Exception as csv_exc:
                st.error(f"Could not process CSV: {csv_exc}")
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------ Model information ------------------------------
elif page == "Model information":
    st.markdown('<div class="eyebrow">WORKSPACE / MODEL INFORMATION</div>', unsafe_allow_html=True)
    st.title("Model information")
    st.markdown(
        '<div class="panel-sub">Details about the Orange model file, domain schema, and usage scope.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="disclaimer">Educational demonstration only. Outputs reflect statistical class probabilities from '
        "<code>heart_model.pkcls</code> and are not medical advice or a clinical diagnosis.</div>",
        unsafe_allow_html=True,
    )

    if model is None:
        st.warning(f"Model file `{MODEL_PATH}` was not found in the current working directory.")
    else:
        domain = model.domain
        attr_names = [a.name for a in domain.attributes]
        class_name = domain.class_var.name if domain.class_var is not None else "None"
        class_values = (
            list(domain.class_var.values)
            if (domain.class_var is not None and domain.class_var.is_discrete)
            else []
        )

        st.markdown(
            f'<div class="panel"><div class="panel-title">Orange Domain Summary</div>'
            f'<div class="panel-sub">Loaded from <code>{MODEL_PATH}</code></div>'
            f'<p><b>Model class:</b> <code>{type(model).__name__}</code></p>'
            f'<p><b>Feature count:</b> {len(attr_names)}</p>'
            f'<p><b>Target variable:</b> <code>{class_name}</code> {class_values}</p>'
            f'<p><b>Target mapping:</b> Target Class (1) = Heart disease / risk present · Non-Target Class (0) = No heart disease</p>'
            f'<p><b>Features:</b> <code>{", ".join(attr_names)}</code></p></div>',
            unsafe_allow_html=True,
        )
