import base64
import json
import math
import os
import pickle
import re
from datetime import datetime

import numpy as np
import Orange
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

st.session_state.setdefault("active_page", "Overview")
st.session_state.setdefault("go_to_assessment", False)

# Apply pending page switch BEFORE instantiating st.radio(..., key="active_page")
if st.session_state.get("go_to_assessment"):
    st.session_state["active_page"] = "Patient assessment"
    st.session_state["go_to_assessment"] = False


@st.cache_data
def load_background_png_uri() -> tuple[str | None, str]:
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
                rel_name = os.path.relpath(path, BASE_DIR)
                return f"data:{mime};base64,{encoded}", f"BG: {rel_name} ({len(raw) // 1024} KB)"
    return None, "BG: fallback (file not found)"


bg_uri, bg_status = load_background_png_uri()

if bg_uri:
    backdrop_css_bg = (
        f'linear-gradient(90deg, rgba(6, 9, 22, .16) 0%, rgba(10, 12, 28, .05) 48%, rgba(8, 10, 24, .01) 100%), '
        f'url("{bg_uri}") center center / cover no-repeat'
    )
else:
    # Anatomical human-heart illustration by Patrick J. Lynch, CC BY 2.5.
    backdrop_css_bg = (
        'linear-gradient(90deg, rgba(6, 9, 22, .36) 0%, rgba(10, 12, 28, .14) 48%, rgba(8, 10, 24, .06) 100%), '
        'url("https://upload.wikimedia.org/wikipedia/commons/a/a0/Heart_anterior_exterior_view.jpg") 72% 38% / cover no-repeat'
    )

# ------------------------------ Liquid Glass Styling ------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {{
        --bg: #060913;
        --glass-border: rgba(255, 226, 238, .28);
        --glass-refract-top: rgba(255, 255, 255, .34);
        --glass-refract-rose: rgba(255, 168, 198, .22);
        --glass-refract-cyan: rgba(132, 236, 250, .18);
        --muted: #d5d7ea;
        --text: #f8f9ff;
        --accent: #ff6286;
        --cyan: #67e0f0;
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    /* Dedicated fixed full-screen backdrop so no container covers the image */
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
    .main {{
        background: transparent !important;
        position: relative;
        z-index: 1;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    /* Liquid Glass Sidebar with Corner Refraction */
    [data-testid="stSidebar"] {{
        background:
            radial-gradient(circle at 8% 4%, var(--glass-refract-rose), transparent 45%),
            radial-gradient(circle at 92% 96%, var(--glass-refract-cyan), transparent 46%),
            linear-gradient(
                165deg,
                rgba(84, 72, 124, .06) 0%,
                rgba(28, 32, 62, .08) 52%,
                rgba(12, 15, 34, .11) 100%
            ) !important;
        border: 1px solid var(--glass-border);
        border-radius: 0 30px 30px 0;
        margin: .6rem 0;
        box-shadow:
            18px 0 60px rgba(0, 0, 0, .20),
            inset 0 1.5px 0 var(--glass-refract-top),
            inset -1.5px 0 18px rgba(255, 210, 228, .14),
            inset 12px 12px 26px rgba(255, 255, 255, .04);
        backdrop-filter: blur(10px) saturate(165%) contrast(104%);
        -webkit-backdrop-filter: blur(10px) saturate(165%) contrast(104%);
    }}
    [data-testid="stSidebar"] > div {{
        padding-top: 1.35rem;
    }}
    [data-testid="stSidebar"] .brand {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -.03em;
        color: #fff;
        margin-bottom: .1rem;
        display: flex;
        align-items: center;
        gap: .45rem;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .65);
    }}
    [data-testid="stSidebar"] .brand span {{
        color: var(--accent);
    }}
    [data-testid="stSidebar"] .side-caption {{
        color: #e6e8f8;
        font-size: .78rem;
        margin-bottom: .4rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {{
        color: #e8ecfc !important;
        font-weight: 700;
        letter-spacing: .12em;
        font-size: .7rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
        background:
            radial-gradient(circle at 0% 0%, rgba(255, 255, 255, .12), transparent 65%),
            linear-gradient(135deg, rgba(255, 255, 255, .015), rgba(255, 255, 255, .003));
        border: 1px solid rgba(255, 228, 238, .18);
        border-radius: 18px;
        padding: .72rem .85rem;
        margin: .34rem 0;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .18),
            inset -1px -1px 8px rgba(132, 236, 250, .06);
        backdrop-filter: blur(8px) saturate(155%);
        -webkit-backdrop-filter: blur(8px) saturate(155%);
        transition: all .2s ease;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background:
            radial-gradient(circle at 12% 10%, rgba(255, 185, 210, .18), transparent 70%),
            linear-gradient(135deg, rgba(255, 255, 255, .05), rgba(255, 180, 200, .02));
        border-color: rgba(255, 212, 226, .34);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background:
            radial-gradient(circle at 10% 8%, rgba(255, 255, 255, .22), transparent 65%),
            linear-gradient(105deg, rgba(255, 108, 144, .42), rgba(146, 76, 128, .30));
        border-color: rgba(255, 224, 236, .56);
        box-shadow:
            0 10px 28px rgba(255, 74, 119, .18),
            inset 0 1.5px 0 rgba(255, 255, 255, .40),
            inset 0 -1px 8px rgba(255, 180, 205, .14);
    }}

    .block-container {{
        max-width: 1580px;
        padding-top: .85rem;
        padding-bottom: 2.5rem;
    }}

    h1, h2, h3 {{
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f8f9ff;
        text-shadow: 0 2px 18px rgba(0, 0, 0, .65);
    }}

    .eyebrow {{
        color: #ffa2b6;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .35rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    /* Liquid Glass Hero Banner with Corner Refraction */
    .hero-layout {{
        min-height: 295px;
        margin: 0 0 1.05rem;
        padding: 2.1rem 2.4rem;
        border: 1px solid var(--glass-border);
        border-radius: 30px;
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 2% 4%, rgba(255, 182, 208, .18), transparent 42%),
            radial-gradient(circle at 96% 94%, rgba(132, 236, 250, .14), transparent 44%),
            linear-gradient(
                105deg,
                rgba(22, 24, 48, .11) 0%,
                rgba(46, 30, 62, .04) 44%,
                rgba(255, 255, 255, .003) 100%
            );
        box-shadow:
            0 24px 70px rgba(0, 0, 0, .16),
            inset 0 1.5px 0 var(--glass-refract-top),
            inset 0 -1.5px 0 rgba(255, 205, 224, .18),
            inset 14px 14px 28px rgba(255, 255, 255, .04);
        backdrop-filter: blur(5px) saturate(155%);
        -webkit-backdrop-filter: blur(5px) saturate(155%);
    }}
    .hero-copy {{
        max-width: 52%;
        position: relative;
        z-index: 1;
    }}
    .hero-kicker {{
        color: #ffd0dc;
        font-size: .72rem;
        letter-spacing: .16em;
        font-weight: 700;
        text-transform: uppercase;
        text-shadow: 0 2px 14px rgba(0, 0, 0, .70);
    }}
    .hero-layout h1 {{
        font-size: clamp(2.55rem, 4.9vw, 3.9rem);
        line-height: 1.03;
        letter-spacing: -.04em;
        margin: .6rem 0 .65rem;
        text-shadow: 0 4px 30px rgba(0, 0, 0, .70);
    }}
    .hero-layout h1 span {{
        color: #ff7e9c;
    }}
    .hero-layout p {{
        color: #f6f3fc;
        font-size: 1.05rem;
        line-height: 1.45;
        margin-bottom: .45rem;
        text-shadow: 0 2px 20px rgba(0, 0, 0, .70);
    }}
    .hero-note {{
        display: inline-block;
        margin-top: .65rem;
        padding: .58rem 1.2rem;
        border: 1px solid rgba(255, 206, 224, .42);
        border-radius: 999px;
        color: #fff2f6;
        background:
            radial-gradient(circle at 12% 15%, rgba(255, 255, 255, .18), transparent 65%),
            linear-gradient(135deg, rgba(255, 255, 255, .03), rgba(255, 120, 155, .025));
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .28),
            inset 0 -1px 6px rgba(132, 236, 250, .10);
        backdrop-filter: blur(7px);
        -webkit-backdrop-filter: blur(7px);
        font-size: .7rem;
        font-weight: 600;
        letter-spacing: .10em;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    /* Liquid Glass Form Container with Corner Refraction */
    div[data-testid="stForm"] {{
        padding: 1.35rem 1.45rem 1.15rem;
        border-radius: 30px !important;
        background:
            radial-gradient(circle at 2% 2%, rgba(255, 186, 212, .16), transparent 44%),
            radial-gradient(circle at 98% 98%, rgba(132, 236, 250, .12), transparent 44%),
            linear-gradient(
                145deg,
                rgba(74, 64, 108, .05) 0%,
                rgba(28, 30, 58, .06) 52%,
                rgba(14, 17, 36, .085) 100%
            ) !important;
        border: 1px solid var(--glass-border) !important;
        box-shadow:
            0 22px 56px rgba(0, 0, 0, .18),
            inset 0 1.5px 0 var(--glass-refract-top),
            inset 0 -1.5px 0 rgba(255, 205, 224, .16),
            inset 12px 12px 24px rgba(255, 255, 255, .03) !important;
        backdrop-filter: blur(9px) saturate(160%) !important;
        -webkit-backdrop-filter: blur(9px) saturate(160%) !important;
    }}

    .form-card-header {{
        display: flex;
        align-items: center;
        gap: .85rem;
        margin-bottom: 1.05rem;
        padding-bottom: .75rem;
        border-bottom: 1px solid rgba(255, 226, 238, .15);
    }}
    .form-card-icon {{
        width: 44px;
        height: 44px;
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        background:
            radial-gradient(circle at 15% 15%, rgba(255, 255, 255, .22), transparent 70%),
            linear-gradient(135deg, rgba(255, 120, 155, .08), rgba(255, 255, 255, .015));
        border: 1px solid rgba(255, 214, 228, .32);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .28);
        color: #ffd0de;
    }}
    .form-card-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #fff;
        line-height: 1.15;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .65);
    }}
    .form-card-sub {{
        font-size: .8rem;
        color: #e8e5f4;
        margin-top: .12rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    /* Custom Field Labels with Inline Icons */
    .field-label {{
        display: flex;
        align-items: center;
        gap: .42rem;
        font-size: .82rem;
        font-weight: 600;
        color: #f8f9ff;
        margin: .35rem 0 .28rem;
        text-shadow: 0 1px 14px rgba(0, 0, 0, .72);
    }}
    .field-label svg {{
        width: 14px;
        height: 14px;
        color: #ffb8ca;
        flex-shrink: 0;
    }}

    /* True Liquid Glass Inputs (BaseWeb + Streamlit wrappers) */
    div[data-testid="stNumberInput"] > div,
    div[data-testid="stNumberInput"] > div > div,
    div[data-testid="stTextInput"] > div,
    div[data-testid="stTextInput"] > div > div,
    div[data-testid="stSelectbox"] > div,
    div[data-testid="stSelectbox"] > div > div,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    div[data-baseweb="select"] > div {{
        background:
            radial-gradient(circle at 6% 10%, rgba(255, 194, 216, .18), transparent 58%),
            radial-gradient(circle at 94% 90%, rgba(132, 236, 250, .14), transparent 58%),
            linear-gradient(140deg, rgba(255, 255, 255, .04), rgba(14, 18, 38, .05)) !important;
        border: 1px solid rgba(255, 228, 240, .26) !important;
        border-radius: 18px !important;
        box-shadow:
            0 8px 24px rgba(0, 0, 0, .12),
            inset 0 1.5px 0 rgba(255, 255, 255, .28),
            inset 0 -1px 8px rgba(132, 236, 250, .10),
            inset 8px 8px 16px rgba(255, 255, 255, .03) !important;
        backdrop-filter: blur(8px) saturate(165%) !important;
        -webkit-backdrop-filter: blur(8px) saturate(165%) !important;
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
        border: none !important;
        box-shadow: none !important;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .68);
    }}
    div[data-testid="stNumberInput"] input::placeholder,
    div[data-testid="stTextInput"] input::placeholder {{
        color: rgba(246, 248, 255, .78) !important;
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
        border-color: rgba(255, 146, 174, .72) !important;
        box-shadow:
            0 0 0 2px rgba(255, 98, 134, .22),
            inset 0 1.5px 0 rgba(255, 255, 255, .36) !important;
    }}
    ul[data-baseweb="menu"],
    div[data-baseweb="popover"] > div {{
        background:
            radial-gradient(circle at 10% 10%, rgba(255, 194, 216, .18), transparent 60%),
            rgba(16, 20, 42, .68) !important;
        border: 1px solid rgba(255, 228, 240, .28) !important;
        border-radius: 18px !important;
        backdrop-filter: blur(14px) saturate(165%) !important;
        -webkit-backdrop-filter: blur(14px) saturate(165%) !important;
    }}
    li[role="option"] {{
        background: transparent !important;
        color: #f8f9ff !important;
    }}
    li[role="option"]:hover,
    li[aria-selected="true"] {{
        background: rgba(255, 114, 144, .28) !important;
    }}

    /* Rounded Refracting Right Column Glass Cards */
    .side-glass-card {{
        border: 1px solid var(--glass-border);
        border-radius: 28px;
        padding: 1.2rem 1.25rem;
        margin: 0 0 .95rem;
        background:
            radial-gradient(circle at 6% 6%, rgba(255, 190, 214, .15), transparent 50%),
            radial-gradient(circle at 95% 94%, rgba(132, 236, 250, .11), transparent 50%),
            linear-gradient(
                145deg,
                rgba(82, 68, 114, .05) 0%,
                rgba(32, 30, 62, .06) 55%,
                rgba(14, 16, 36, .08) 100%
            );
        box-shadow:
            0 20px 50px rgba(0, 0, 0, .16),
            inset 0 1.5px 0 var(--glass-refract-top),
            inset 0 -1px 0 rgba(255, 205, 224, .14),
            inset 10px 10px 20px rgba(255, 255, 255, .03);
        backdrop-filter: blur(9px) saturate(160%);
        -webkit-backdrop-filter: blur(9px) saturate(160%);
    }}
    .side-card-title {{
        color: #fff;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.02rem;
        margin-bottom: .65rem;
        display: flex;
        align-items: center;
        gap: .5rem;
        text-shadow: 0 2px 14px rgba(0, 0, 0, .68);
    }}
    .side-glass-card p {{
        color: #f4f1fa;
        font-size: .83rem;
        line-height: 1.58;
        margin: 0;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .68);
    }}
    .side-card-foot {{
        color: #e0e4f4;
        font-size: .74rem;
        margin-top: .8rem;
        padding-top: .6rem;
        border-top: 1px solid rgba(255, 226, 238, .14);
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}
    .side-glass-card ul {{
        padding-left: 1.15rem;
        margin: .35rem 0 0;
        color: #f8f5fe;
        font-size: .82rem;
        line-height: 1.85;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .68);
    }}
    .side-glass-card li::marker {{
        color: #74e8b8;
    }}
    .side-glass-card.warning {{
        border-color: rgba(255, 198, 140, .36);
        box-shadow:
            0 20px 50px rgba(0, 0, 0, .16),
            inset 0 1.5px 0 rgba(255, 235, 200, .32),
            inset 0 -1px 10px rgba(255, 185, 120, .10);
    }}

    /* Rounded Refracting Glass Panels, Stats, Metrics & Expanders */
    .panel, .stat, div[data-testid="stMetric"], div[data-testid="stExpander"] {{
        border-radius: 26px !important;
        background:
            radial-gradient(circle at 5% 6%, rgba(255, 190, 214, .14), transparent 50%),
            radial-gradient(circle at 95% 94%, rgba(132, 236, 250, .10), transparent 50%),
            linear-gradient(
                145deg,
                rgba(76, 66, 110, .05) 0%,
                rgba(26, 28, 56, .06) 55%,
                rgba(12, 15, 34, .08) 100%
            ) !important;
        border: 1px solid var(--glass-border) !important;
        box-shadow:
            0 18px 46px rgba(0, 0, 0, .16),
            inset 0 1.5px 0 var(--glass-refract-top),
            inset 0 -1px 0 rgba(255, 205, 224, .14),
            inset 10px 10px 20px rgba(255, 255, 255, .03) !important;
        backdrop-filter: blur(9px) saturate(160%) !important;
        -webkit-backdrop-filter: blur(9px) saturate(160%) !important;
    }}
    .panel {{
        border-radius: 26px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
    }}
    .panel-title {{
        color: #f8f9ff;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: .2rem;
        text-shadow: 0 1px 14px rgba(0, 0, 0, .68);
    }}
    .panel-sub {{
        color: #eaedf8 !important;
        font-size: .83rem;
        margin-bottom: .85rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}
    .stat {{
        border-radius: 24px !important;
        padding: 1rem 1.15rem;
        min-height: 108px;
    }}
    .stat-label {{
        color: #ecf0fa !important;
        font-size: .76rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}
    .stat-value {{
        color: #fff;
        font-family: 'Space Grotesk';
        font-size: 1.85rem;
        font-weight: 700;
        margin-top: .25rem;
        text-shadow: 0 2px 16px rgba(0, 0, 0, .68);
    }}
    .stat-note {{
        color: #e6eaf8 !important;
        font-size: .76rem;
        margin-top: .15rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    .disclaimer {{
        border: 1px solid rgba(132, 236, 250, .34);
        border-left: 3px solid var(--cyan);
        border-radius: 22px;
        background:
            radial-gradient(circle at 4% 10%, rgba(132, 236, 250, .14), transparent 60%),
            linear-gradient(135deg, rgba(28, 56, 78, .08), rgba(14, 26, 44, .11));
        color: #f4f8fd;
        padding: .85rem 1.05rem;
        font-size: .83rem;
        line-height: 1.5;
        margin: .8rem 0 1.2rem;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .24),
            inset 0 -1px 8px rgba(132, 236, 250, .08);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    /* Translucent Refracting Pill Gradient Buttons & Download Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stDownloadButton"] > button {{
        min-height: 2.95rem;
        border-radius: 999px !important;
        border: 1px solid rgba(255, 224, 236, .48) !important;
        background:
            radial-gradient(circle at 18% 15%, rgba(255, 255, 255, .24), transparent 65%),
            linear-gradient(100deg, rgba(255, 114, 144, .52), rgba(214, 72, 116, .46)) !important;
        color: #fff !important;
        font-weight: 700;
        font-size: .95rem;
        letter-spacing: .01em;
        padding: .7rem 1.65rem;
        box-shadow:
            0 12px 32px rgba(235, 64, 112, .20),
            inset 0 1.5px 0 rgba(255, 255, 255, .38),
            inset 0 -1px 8px rgba(255, 195, 218, .16) !important;
        backdrop-filter: blur(8px) saturate(160%) !important;
        -webkit-backdrop-filter: blur(8px) saturate(160%) !important;
        transition: transform .18s ease, filter .18s ease, box-shadow .18s ease;
    }}
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stDownloadButton"] > button:hover {{
        filter: brightness(1.08);
        transform: translateY(-1px);
        box-shadow:
            0 14px 36px rgba(235, 64, 112, .28),
            inset 0 1.5px 0 rgba(255, 255, 255, .44) !important;
    }}

    [data-testid="stProgressBar"] > div > div {{
        background: linear-gradient(90deg, #f04468, #ff9b72);
    }}

    .gauge-wrap {{
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 1.15rem 0 .4rem;
    }}
    .gauge {{
        width: 205px;
        height: 205px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: conic-gradient(#ff6381 var(--pct), rgba(36, 51, 75, .20) 0);
        position: relative;
        box-shadow: 0 0 42px rgba(255, 85, 118, .14);
    }}
    .gauge:before {{
        content: "";
        position: absolute;
        inset: 13px;
        border-radius: 50%;
        background: radial-gradient(circle at 20% 18%, rgba(255, 255, 255, .14), rgba(12, 18, 36, .24));
        border: 1px solid rgba(255, 226, 238, .28);
        box-shadow: inset 0 1.5px 0 rgba(255, 255, 255, .24);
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
        text-shadow: 0 2px 16px rgba(0, 0, 0, .70);
    }}
    .gauge-caption {{
        color: #dce6f4;
        font-size: .72rem;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-top: .35rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    .small-muted {{
        color: #e6eaf8 !important;
        font-size: .78rem;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}
    .inner-page-head {{
        padding: .45rem 0 .9rem;
    }}

    /* Rounded Refracting Alerts ("Orange model loaded", etc.) */
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div {{
        border-radius: 22px !important;
        background:
            radial-gradient(circle at 5% 12%, rgba(132, 236, 250, .14), transparent 55%),
            radial-gradient(circle at 95% 88%, rgba(255, 178, 206, .12), transparent 55%),
            linear-gradient(135deg, rgba(24, 48, 66, .12), rgba(14, 22, 40, .16)) !important;
        border: 1px solid rgba(255, 226, 238, .26) !important;
        box-shadow:
            0 12px 30px rgba(0, 0, 0, .14),
            inset 0 1.5px 0 rgba(255, 255, 255, .26),
            inset 0 -1px 8px rgba(132, 236, 250, .08) !important;
        backdrop-filter: blur(8px) saturate(155%) !important;
        -webkit-backdrop-filter: blur(8px) saturate(155%) !important;
    }}
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {{
        color: #f6f8ff !important;
        text-shadow: 0 1px 12px rgba(0, 0, 0, .65);
    }}

    button:focus-visible, input:focus-visible, select:focus-visible {{
        outline: 2px solid #ff91a6 !important;
        outline-offset: 2px !important;
    }}

    @media (max-width: 1050px) {{
        .hero-copy {{ max-width: 65%; }}
    }}
    @media (max-width: 760px) {{
        .hero-copy {{ max-width: 100%; }}
        .hero-layout {{ padding: 1.4rem; min-height: 255px; }}
        .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
    }}
    @media (prefers-reduced-transparency: reduce) {{
        .hero-layout, .panel, .stat, [data-testid="stSidebar"], div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stAlert"] {{
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
            background: rgba(13, 19, 35, .96) !important;
        }}
    }}

    footer {{ visibility: hidden; }}
    </style>
    <div class="heartiq-fixed-bg"></div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------ Inline SVG Icons ------------------------------
ICONS = {
    "user": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M4 20c1.8-3.6 5-5.5 8-5.5s6.2 1.9 8 5.5"/></svg>',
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


def field_label(icon_key: str, text: str):
    st.markdown(
        f'<div class="field-label">{ICONS[icon_key]}<span>{text}</span></div>',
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
    if orange_model is None:
        raise ValueError("Model is not loaded. Ensure heart_model.pkcls exists in the app directory.")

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


def build_summary_exports(result: dict) -> tuple[str, str, str]:
    subject_label = result.get("user_name") or "Anonymous User"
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
        "user_name": subject_label,
        "probabilities": {
            "target_class_1": round(prob, 6),
            "target_class_1_percent": round(prob * 100, 2),
            "non_target_class_0": round(neg_prob, 6),
            "non_target_class_0_percent": round(neg_prob * 100, 2),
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
        f"Generated At       : {generated_at}",
        f"User Name          : {subject_label}",
        f"Target Class (1)   : {prob * 100:.2f}%",
        f"Non-Target Class(0): {neg_prob * 100:.2f}%",
        f"Log-Odds (Logit)   : {logit:.5f}",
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
    return txt_str, json_str, f"heartiq_summary_{slug}"


def render_download_actions(result: dict, key_prefix: str):
    txt_str, json_str, file_stem = build_summary_exports(result)
    d1, d2 = st.columns(2, gap="small")
    with d1:
        st.download_button(
            label="Download TXT Summary",
            data=txt_str,
            file_name=f"{file_stem}.txt",
            mime="text/plain",
            key=f"{key_prefix}_txt",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download JSON Summary",
            data=json_str,
            file_name=f"{file_stem}.json",
            mime="application/json",
            key=f"{key_prefix}_json",
            use_container_width=True,
        )


def render_patient_assessment(model, form_key: str = "patient_profile_form", standalone: bool = False):
    if standalone:
        st.markdown('<div class="eyebrow">WORKSPACE / PATIENT ASSESSMENT</div>', unsafe_allow_html=True)
        st.title("Patient profile")
        st.markdown(
            '<div class="panel-sub">Enter the patient name and 13 attributes expected by the trained model. Leave numeric fields blank to use example defaults.</div>',
            unsafe_allow_html=True,
        )

    with st.form(form_key):
        st.markdown(
            f"""
            <div class="form-card-header">
              <div class="form-card-icon">{ICONS["patient_header"]}</div>
              <div>
                <div class="form-card-title">Patient Input</div>
                <div class="form-card-sub">Enter the user name and patient clinical details below</div>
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
            label_visibility="collapsed",
        )

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            field_label("user", "Age (Years)")
            age = st.number_input("Age (Years)", 1, 120, None, 1, placeholder="Enter value... (e.g. 54)", label_visibility="collapsed")

            field_label("heart", "Chest Pain Type (0-3)")
            cp = st.selectbox(
                "Chest Pain Type (0-3)",
                [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "0 — Typical angina",
                    1: "1 — Atypical angina",
                    2: "2 — Non-anginal pain",
                    3: "3 — Asymptomatic",
                }[x],
                label_visibility="collapsed",
            )

            field_label("drop", "Serum Cholesterol")
            chol = st.number_input("Serum Cholesterol", 80, 700, None, 1, placeholder="Enter value... (e.g. 240)", label_visibility="collapsed")

            field_label("ecg", "Resting ECG (0-2)")
            restecg = st.selectbox(
                "Resting ECG (0-2)",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "0 — Normal",
                    1: "1 — ST-T wave abnormality",
                    2: "2 — Left ventricular hypertrophy",
                }[x],
                label_visibility="collapsed",
            )

            field_label("bolt", "Exercise Induced Angina")
            exang = st.selectbox(
                "Exercise Induced Angina",
                [0, 1],
                format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
                label_visibility="collapsed",
            )

            field_label("trend", "Slope of Peak Exercise ST")
            slope = st.selectbox(
                "Slope of Peak Exercise ST",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "0 — Upsloping",
                    1: "1 — Flat",
                    2: "2 — Downsloping",
                }[x],
                label_visibility="collapsed",
            )

            field_label("shield", "Thalassemia (0-3)")
            thal = st.selectbox(
                "Thalassemia (0-3)",
                [0, 1, 2, 3],
                index=2,
                format_func=lambda x: {
                    0: "0 — Null / code 0",
                    1: "1 — Fixed defect",
                    2: "2 — Normal",
                    3: "3 — Reversible defect",
                }[x],
                label_visibility="collapsed",
            )

        with col2:
            field_label("sex", "Sex (0=F, 1=M)")
            sex = st.selectbox(
                "Sex (0=F, 1=M)",
                [0, 1],
                format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
                label_visibility="collapsed",
            )

            field_label("pulse", "Resting Blood Pressure")
            trestbps = st.number_input("Resting Blood Pressure", 50, 260, None, 1, placeholder="Enter value... (e.g. 130)", label_visibility="collapsed")

            field_label("sugar", "Fasting Blood Sugar > 120")
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120",
                [0, 1],
                format_func=lambda x: "0 — No (<= 120 mg/dl)" if x == 0 else "1 — Yes (> 120 mg/dl)",
                label_visibility="collapsed",
            )

            field_label("heart", "Max Heart Rate")
            thalach = st.number_input("Max Heart Rate", 40, 250, None, 1, placeholder="Enter value... (e.g. 150)", label_visibility="collapsed")

            field_label("trend", "ST Depression (Oldpeak)")
            oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 10.0, None, 0.1, placeholder="Enter value... (e.g. 1.0)", label_visibility="collapsed")

            field_label("vessels", "Major Vessels (0-3)")
            ca = st.selectbox("Major Vessels (0-3)", [0, 1, 2, 3, 4], label_visibility="collapsed")

        st.write("")
        submitted = st.form_submit_button("Predict Risk", use_container_width=True)

    if submitted:
        clean_name = user_name.strip() if user_name and user_name.strip() else "Anonymous User"
        st.session_state["user_name"] = clean_name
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
        try:
            prob, neg_prob, raw_probs, pos_idx, mapped_row = predict_heart_disease_prob(model, values)
            st.session_state["last_prediction"] = {
                "user_name": clean_name,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "prob": prob,
                "neg_prob": neg_prob,
                "raw_probs": raw_probs,
                "mapped_row": mapped_row,
                "values": values,
            }
            st.success(f"Model inference completed for {clean_name}.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        pct = result["prob"] * 100
        subject_label = result.get("user_name") or "Anonymous User"
        st.markdown(f"### Latest model output — {subject_label}")
        g1, g2 = st.columns([1, 1.35])
        with g1:
            st.markdown(
                f'<div class="panel"><div class="panel-title">Target class probability ({subject_label})</div>'
                f'<div class="gauge-wrap"><div class="gauge" style="--pct:{pct:.2f}%">'
                f'<div class="gauge-inner"><div class="gauge-number">{pct:.1f}%</div>'
                f'<div class="gauge-caption">Target class 1</div></div></div></div>'
                f'<div class="small-muted" style="text-align:center">Statistical output from this trained model</div></div>',
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                f'<div class="panel"><div class="panel-title">Probability comparison</div><div class="panel-sub">Profile: {subject_label}</div>',
                unsafe_allow_html=True,
            )
            st.metric("Target class (1)", f"{pct:.1f}%")
            st.progress(min(max(result["prob"], 0.0), 1.0))
            st.metric("Non-target class (0)", f'{result["neg_prob"] * 100:.1f}%')
            st.progress(min(max(result["neg_prob"], 0.0), 1.0))
            st.markdown("</div>", unsafe_allow_html=True)

        render_download_actions(result, key_prefix=f"dl_{form_key}")
        st.write("")
        st.caption(
            "These percentages describe the model's output classes; they should not be interpreted as a clinical diagnosis or personal medical risk."
        )
        with st.expander("Inspect mapped input vector and calculation"):
            st.write(f"**User name:** `{subject_label}`")
            st.write("**Mapped input vector (Orange feature order):**")
            st.code(str(result["mapped_row"]))
            p = min(max(result["prob"], 1e-12), 1 - 1e-12)
            logit = math.log(p / (1 - p))
            sigmoid = 1 / (1 + math.exp(-logit))
            st.write(f"Log-odds / logit: `{logit:.5f}`")
            st.write(f"Sigmoid check: `{sigmoid:.6f}`")


# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><span style="color:#ff86a4;">♡</span> Heart<span>IQ</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-caption">Cardiovascular Risk Analytics</div>', unsafe_allow_html=True)
    if st.session_state.get("user_name"):
        st.markdown(f'<div class="small-muted">Active user: <b>{st.session_state["user_name"]}</b></div>', unsafe_allow_html=True)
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
    st.markdown(f'<div class="small-muted">{bg_status}</div>', unsafe_allow_html=True)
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
        '<div class="panel-sub">Inspect the latest model run, probability distribution, and feature inputs.</div>',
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
        prob = result["prob"]
        neg_prob = result["neg_prob"]
        p = min(max(prob, 1e-12), 1 - 1e-12)
        logit = math.log(p / (1 - p))

        st.markdown(f'<div class="panel-sub">Latest assessment for <b>{subject_label}</b></div>', unsafe_allow_html=True)
        render_download_actions(result, key_prefix="dl_analytics")
        st.write("")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f'<div class="stat"><div class="stat-label">Target Class (1)</div>'
                f'<div class="stat-value">{prob * 100:.1f}%</div>'
                f'<div class="stat-note">Model output probability</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="stat"><div class="stat-label">Non-Target Class (0)</div>'
                f'<div class="stat-value">{neg_prob * 100:.1f}%</div>'
                f'<div class="stat-note">Complementary probability</div></div>',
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
        st.markdown('<div class="panel"><div class="panel-title">Submitted clinical inputs</div>', unsafe_allow_html=True)
        st.dataframe(
            [{"Attribute": "User Name", "Value": subject_label}]
            + [{"Attribute": k, "Value": v} for k, v in result["values"].items()],
            use_container_width=True,
            hide_index=True,
        )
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
            f'<p><b>Features:</b> <code>{", ".join(attr_names)}</code></p></div>',
            unsafe_allow_html=True,
        )
