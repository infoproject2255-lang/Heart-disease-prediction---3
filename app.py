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
    page_title="HeartIQ | Cardiovascular Risk Analytics",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "heart_model.pkcls"

st.session_state.setdefault("active_page", "Dashboard")
st.session_state.setdefault("go_to_assessment", False)

if st.session_state["go_to_assessment"]:
    st.session_state["active_page"] = "Patient Assessment"
    st.session_state["go_to_assessment"] = False

# ------------------------------ Liquid Glass Styling ------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --glass-surface: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.09) 0%,
            rgba(255, 255, 255, 0.03) 50%,
            rgba(242, 106, 126, 0.05) 100%
        );
        --glass-border: rgba(255, 255, 255, 0.16);
        --glass-shine: inset 0 1px 0 rgba(255, 255, 255, 0.24), inset 0 -1px 0 rgba(255, 255, 255, 0.04);
        --glass-shadow: 0 18px 45px rgba(0, 0, 0, 0.42), 0 0 1px rgba(255, 255, 255, 0.2);
        --coral: #f46b82;
        --text-main: #f8fafc;
        --text-muted: #9aa7bd;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--text-main);
    }

    /* Deep ambient backdrop with glowing crimson & indigo light pools */
    .stApp {
        background:
            radial-gradient(ellipse 52% 45% at 64% 24%, rgba(228, 52, 85, 0.34) 0%, rgba(135, 24, 52, 0.14) 52%, transparent 78%),
            radial-gradient(ellipse 45% 42% at 88% 72%, rgba(168, 42, 78, 0.22) 0%, transparent 72%),
            radial-gradient(ellipse 50% 45% at 22% 85%, rgba(36, 72, 138, 0.28) 0%, transparent 72%),
            radial-gradient(ellipse 40% 35% at 18% 18%, rgba(88, 36, 112, 0.22) 0%, transparent 70%),
            linear-gradient(160deg, #070911 0%, #0e1322 48%, #150c18 100%);
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    /* ---------------- Floating Liquid Glass Sidebar ---------------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            rgba(255, 255, 255, 0.07) 0%,
            rgba(18, 22, 36, 0.58) 55%,
            rgba(255, 105, 135, 0.05) 100%
        ) !important;
        backdrop-filter: blur(28px) saturate(165%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(165%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: 12px 0 40px rgba(0, 0, 0, 0.45);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
    }

    .brand-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 0.35rem 0.4rem 1.35rem 0.4rem;
    }
    .brand-badge {
        width: 42px;
        height: 42px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(244, 107, 130, 0.35), rgba(255, 255, 255, 0.06));
        border: 1px solid rgba(255, 165, 180, 0.45);
        box-shadow: var(--glass-shine), 0 8px 24px rgba(244, 107, 130, 0.28);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.3rem;
    }
    .brand-name {
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .brand-tag {
        font-size: 0.65rem;
        color: var(--text-muted);
        margin-top: 2px;
    }

    div[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.45rem;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid transparent;
        border-radius: 14px;
        padding: 0.68rem 0.95rem !important;
        transition: all 0.22s ease;
        cursor: pointer;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.07);
        border-color: rgba(255, 255, 255, 0.12);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(
            95deg,
            rgba(244, 107, 130, 0.44) 0%,
            rgba(244, 107, 130, 0.18) 70%,
            rgba(255, 255, 255, 0.04) 100%
        ) !important;
        border: 1px solid rgba(255, 165, 180, 0.42) !important;
        box-shadow: var(--glass-shine), 0 10px 24px rgba(244, 107, 130, 0.22);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #f1f5f9 !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    .sidebar-glass-widget {
        margin-top: 2.2rem;
        background: var(--glass-surface);
        border: 1px solid var(--glass-border);
        box-shadow: var(--glass-shine), 0 14px 32px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(22px) saturate(150%);
        border-radius: 18px;
        padding: 1rem 1.05rem;
    }

    /* ---------------- Floating Glass Hero Banner ---------------- */
    .liquid-hero {
        position: relative;
        border-radius: 28px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 1.25rem;
        background:
            radial-gradient(circle at 72% 48%, rgba(244, 72, 106, 0.36), rgba(244, 72, 106, 0.06) 52%, transparent 75%),
            linear-gradient(135deg, rgba(255, 255, 255, 0.09) 0%, rgba(255, 255, 255, 0.025) 100%);
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: var(--glass-shine), 0 26px 65px rgba(0, 0, 0, 0.48);
        backdrop-filter: blur(26px) saturate(165%);
        -webkit-backdrop-filter: blur(26px) saturate(165%);
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero-left {
        max-width: 540px;
        z-index: 2;
    }
    .hero-h1 {
        font-size: clamp(2.15rem, 3.6vw, 3.25rem);
        font-weight: 700;
        line-height: 1.12;
        letter-spacing: -0.03em;
        margin: 0 0 0.7rem 0;
        color: #ffffff;
    }
    .hero-h1 .accent {
        color: #f48b9c;
    }
    .hero-desc {
        color: #d0d9e8;
        font-size: 0.98rem;
        line-height: 1.5;
        margin: 0;
    }
    .powered-pill {
        position: absolute;
        top: 18px;
        right: 22px;
        z-index: 3;
        background: rgba(15, 19, 32, 0.55);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.16);
        box-shadow: var(--glass-shine);
        border-radius: 999px;
        padding: 0.36rem 0.88rem;
        font-size: 0.75rem;
        color: #f1f5f9;
        display: flex;
        align-items: center;
        gap: 7px;
    }
    .orb-orange {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #ffc15e, #f97316 70%, #c2410c);
        display: inline-block;
    }
    .orb-green {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #4ade80;
        box-shadow: 0 0 8px #4ade80;
        display: inline-block;
    }

    /* ---------------- Floating Glass Panels ---------------- */
    .glass-panel {
        background: var(--glass-surface);
        border: 1px solid var(--glass-border);
        box-shadow: var(--glass-shine), var(--glass-shadow);
        backdrop-filter: blur(24px) saturate(160%);
        -webkit-backdrop-filter: blur(24px) saturate(160%);
        border-radius: 22px;
        padding: 1.3rem 1.4rem;
        margin-bottom: 1rem;
        transition: transform 0.22s ease, border-color 0.22s ease;
    }
    .glass-panel:hover {
        border-color: rgba(255, 255, 255, 0.26);
    }

    .panel-heading {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 1.02rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.18rem;
    }
    .panel-caption {
        font-size: 0.76rem;
        color: var(--text-muted);
        margin-bottom: 1rem;
    }

    /* Make st.form transparent so its inner floating glass tiles stand out */
    div[data-testid="stForm"] {
        background: linear-gradient(
            155deg,
            rgba(255, 255, 255, 0.065) 0%,
            rgba(255, 255, 255, 0.02) 100%
        ) !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: var(--glass-shine), 0 22px 55px rgba(0, 0, 0, 0.45) !important;
        backdrop-filter: blur(26px) saturate(160%) !important;
        -webkit-backdrop-filter: blur(26px) saturate(160%) !important;
        border-radius: 26px !important;
        padding: 1.4rem 1.5rem !important;
    }

    /* Individual floating glass input tiles */
    div[data-testid="stNumberInput"],
    div[data-testid="stSelectbox"] {
        background: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.08) 0%,
            rgba(255, 255, 255, 0.025) 100%
        ) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: var(--glass-shine), 0 10px 24px rgba(0, 0, 0, 0.28) !important;
        backdrop-filter: blur(18px) !important;
        border-radius: 16px !important;
        padding: 0.65rem 0.8rem 0.7rem 0.8rem !important;
        margin-bottom: 0.45rem !important;
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    div[data-testid="stNumberInput"]:hover,
    div[data-testid="stSelectbox"]:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 165, 180, 0.34) !important;
        box-shadow: var(--glass-shine), 0 14px 30px rgba(0, 0, 0, 0.38) !important;
    }

    div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label p {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #f8fafc !important;
    }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div > div {
        background: rgba(10, 13, 24, 0.45) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        border-radius: 10px !important;
        font-size: 0.83rem !important;
    }

    /* Glassy Coral Pill Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(
            100deg,
            rgba(244, 107, 130, 0.88) 0%,
            rgba(206, 72, 98, 0.88) 100%
        ) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 195, 206, 0.48) !important;
        box-shadow: var(--glass-shine), 0 12px 30px rgba(232, 85, 115, 0.36) !important;
        backdrop-filter: blur(14px) !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.58rem 1.45rem !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 220, 226, 0.75) !important;
        box-shadow: var(--glass-shine), 0 16px 38px rgba(244, 107, 130, 0.5) !important;
    }

    .highlights-list {
        list-style: none;
        padding: 0;
        margin: 0.5rem 0 0 0;
    }
    .highlights-list li {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 0.83rem;
        color: #dce4f2;
        margin-bottom: 0.52rem;
    }
    .tick {
        color: #f48b9c;
        font-weight: 700;
    }

    .glass-disclaimer {
        background: linear-gradient(
            145deg,
            rgba(244, 107, 130, 0.14) 0%,
            rgba(35, 18, 28, 0.52) 100%
        );
        border: 1px solid rgba(244, 107, 130, 0.32);
        box-shadow: var(--glass-shine), 0 16px 38px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(22px);
        border-radius: 20px;
        padding: 1.15rem 1.3rem;
    }

    /* Gauge */
    .gauge-wrap { display:flex; align-items:center; justify-content:center; padding:0.9rem 0; }
    .gauge {
        width: 190px; height: 190px; border-radius: 50%;
        display:flex; align-items:center; justify-content:center;
        background: conic-gradient(#f46b82 var(--pct), rgba(255,255,255,0.09) 0);
        position:relative;
        box-shadow: 0 0 38px rgba(244, 107, 130, 0.25);
    }
    .gauge:before {
        content:""; position:absolute; inset:14px; border-radius:50%;
        background:rgba(15, 19, 33, 0.85);
        backdrop-filter: blur(16px);
        border:1px solid rgba(255,255,255,0.14);
    }
    .gauge-inner { position:relative; text-align:center; }
    .gauge-number { color:#fff; font-size:2.15rem; font-weight:800; line-height:1.1; }
    .gauge-caption { color:#9aa7bd; font-size:0.68rem; letter-spacing:0.12em; text-transform:uppercase; margin-top:0.3rem; }

    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------ Model Inference ------------------------------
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


# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-badge">🫀</div>
            <div>
                <div class="brand-name">HeartIQ</div>
                <div class="brand-tag">Cardiovascular Risk Analytics</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    NAV_OPTIONS = [
        "🏠  Dashboard",
        "👤  Patient Assessment",
        "📊  Prediction Analytics",
        "🧠  Model Information",
        "ℹ️  About",
    ]
    NAV_MAP = {
        "Dashboard": "🏠  Dashboard",
        "Patient Assessment": "👤  Patient Assessment",
        "Prediction Analytics": "📊  Prediction Analytics",
        "Model Information": "🧠  Model Information",
        "About": "ℹ️  About",
    }
    REVERSE_NAV = {v: k for k, v in NAV_MAP.items()}

    current_label = NAV_MAP.get(st.session_state["active_page"], "🏠  Dashboard")
    selected_label = st.radio(
        "Navigation",
        NAV_OPTIONS,
        index=NAV_OPTIONS.index(current_label),
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = REVERSE_NAV[selected_label]
    page = st.session_state["active_page"]

    model = load_model(MODEL_PATH)
    status_html = (
        '<span style="color:#4ade80;font-size:0.74rem;">● Orange Model Ready</span>'
        if model is not None
        else '<span style="color:#f87171;font-size:0.74rem;">● heart_model.pkcls Missing</span>'
    )

    st.markdown(
        f"""
        <div class="sidebar-glass-widget">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;color:#f48b9c;font-size:0.85rem;">
                <span>💓 〰️〰️</span>
                <span>❤️</span>
            </div>
            <div style="font-size:0.82rem;font-weight:600;color:#f1f5f9;line-height:1.35;">
                AI for a<br>Healthier Tomorrow
            </div>
            <div style="margin-top:0.65rem;padding-top:0.55rem;border-top:1px solid rgba(255,255,255,0.1);">
                {status_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------ Reusable Patient Form & Results ------------------------------
def render_patient_form_and_results(form_key: str):
    with st.form(form_key):
        st.markdown(
            """
            <div class="panel-heading">👤 Patient Input</div>
            <div class="panel-caption">Enter the patient details below</div>
            """,
            unsafe_allow_html=True,
        )

        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            age = st.number_input("📅 Age (years)", 1, 120, 54, 1)
        with r1c2:
            sex = st.selectbox(
                "⚥ Gender",
                [0, 1],
                format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
            )
        with r1c3:
            cp = st.selectbox(
                "💓 Chest Pain Type",
                [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "0 — Typical Angina",
                    1: "1 — Atypical Angina",
                    2: "2 — Non-anginal Pain",
                    3: "3 — Asymptomatic",
                }[x],
            )

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            trestbps = st.number_input("🩸 Resting Blood Pressure (mm Hg)", 50, 260, 130, 1)
        with r2c2:
            chol = st.number_input("🧪 Cholesterol (mg/dl)", 80, 700, 240, 1)
        with r2c3:
            fbs = st.selectbox(
                "🍬 Fasting Blood Sugar > 120 mg/dl",
                [0, 1],
                format_func=lambda x: "0 — False (≤ 120 mg/dl)" if x == 0 else "1 — True (> 120 mg/dl)",
            )

        r3c1, r3c2, r3c3 = st.columns(3)
        with r3c1:
            restecg = st.selectbox(
                "📈 Resting ECG",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "0 — Normal",
                    1: "1 — ST-T Abnormality",
                    2: "2 — LV Hypertrophy",
                }[x],
            )
        with r3c2:
            thalach = st.number_input("❤️ Max Heart Rate (bpm)", 40, 250, 150, 1)
        with r3c3:
            exang = st.selectbox(
                "🏃 Exercise Induced Angina",
                [0, 1],
                format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
            )

        r4c1, r4c2, r4c3 = st.columns(3)
        with r4c1:
            oldpeak = st.number_input("📉 Oldpeak (ST Depression)", 0.0, 10.0, 1.0, 0.1)
        with r4c2:
            slope = st.selectbox(
                "📐 Slope",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "0 — Upsloping",
                    1: "1 — Flat",
                    2: "2 — Downsloping",
                }[x],
            )
        with r4c3:
            thal = st.selectbox(
                "🧬 Thalassemia",
                [0, 1, 2, 3],
                index=2,
                format_func=lambda x: {
                    0: "0 — Null / Normal",
                    1: "1 — Fixed Defect",
                    2: "2 — Normal",
                    3: "3 — Reversible Defect",
                }[x],
            )

        r5c1, r5c2, r5c3 = st.columns(3)
        with r5c1:
            ca = st.selectbox(
                "🔬 Major Vessels Coloured (ca)",
                [0, 1, 2, 3, 4],
            )

        st.write("")
        b1, b2, b3 = st.columns([1.1, 1.3, 1.1])
        with b2:
            submitted = st.form_submit_button("💓 Predict Risk  →", use_container_width=True)

    if submitted:
        if model is None:
            st.error(f"`{MODEL_PATH}` not found. Place it in the same directory as `app.py`.")
        else:
            values = {
                "age": float(age),
                "sex": float(sex),
                "cp": float(cp),
                "trestbps": float(trestbps),
                "chol": float(chol),
                "fbs": float(fbs),
                "restecg": float(restecg),
                "thalach": float(thalach),
                "exang": float(exang),
                "oldpeak": float(oldpeak),
                "slope": float(slope),
                "ca": float(ca),
                "thal": float(thal),
            }
            try:
                prob, neg_prob, raw_probs, pos_idx, mapped_row = predict_heart_disease_prob(model, values)
                st.session_state["last_prediction"] = {
                    "prob": prob,
                    "neg_prob": neg_prob,
                    "raw_probs": raw_probs,
                    "mapped_row": mapped_row,
                    "values": values,
                }
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        pct = result["prob"] * 100
        neg_pct = result["neg_prob"] * 100
        st.markdown('<div class="glass-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.markdown('<div class="panel-heading">📊 Model Risk Prediction Output</div>', unsafe_allow_html=True)
        g1, g2 = st.columns([1, 1.4])
        with g1:
            st.markdown(
                f"""
                <div class="gauge-wrap">
                    <div class="gauge" style="--pct:{pct:.2f}%">
                        <div class="gauge-inner">
                            <div class="gauge-number">{pct:.1f}%</div>
                            <div class="gauge-caption">Target Class 1</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.metric("Target Class (1) Probability", f"{pct:.1f}%")
            st.progress(min(max(result["prob"], 0.0), 1.0))
            st.metric("Non-Target Class (0) Probability", f"{neg_pct:.1f}%")
            st.progress(min(max(result["neg_prob"], 0.0), 1.0))
        with st.expander("Inspect mapped input vector & log-odds"):
            st.code(str(result["mapped_row"]))
            p = min(max(result["prob"], 1e-12), 1 - 1e-12)
            logit = math.log(p / (1 - p))
            st.write(f"Log-odds / logit: `{logit:.5f}`")
        st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------ Page 1: Dashboard ------------------------------
if page == "Dashboard":
    st.markdown(
        """
        <div class="liquid-hero">
            <div class="powered-pill">
                <span>Powered by Orange</span>
                <span class="orb-orange"></span>
                <span class="orb-green"></span>
            </div>
            <div class="hero-left">
                <h1 class="hero-h1">Your <span class="accent">Heart.</span><br><span class="accent">Our Analysis.</span></h1>
                <p class="hero-desc">Advanced Machine Learning for Cardiovascular Risk Prediction</p>
            </div>
            <div style="z-index:1;">
                <svg width="240" height="195" viewBox="0 0 240 200" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <radialGradient id="glowAura" cx="50%" cy="50%" r="50%">
                            <stop offset="0%" stop-color="#ff4d73" stop-opacity="0.72"/>
                            <stop offset="55%" stop-color="#b51d42" stop-opacity="0.28"/>
                            <stop offset="100%" stop-color="#ff4d73" stop-opacity="0"/>
                        </radialGradient>
                        <linearGradient id="glassHeart" x1="55" y1="28" x2="185" y2="172" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#ff9ebb" stop-opacity="0.95"/>
                            <stop offset="48%" stop-color="#e12d53" stop-opacity="0.88"/>
                            <stop offset="100%" stop-color="#6e1127" stop-opacity="0.92"/>
                        </linearGradient>
                    </defs>
                    <circle cx="125" cy="100" r="96" fill="url(#glowAura)"/>
                    <ellipse cx="52" cy="68" rx="14" ry="9" transform="rotate(-25 52 68)" fill="#ff758f" fill-opacity="0.45"/>
                    <ellipse cx="195" cy="138" rx="12" ry="8" transform="rotate(20 195 138)" fill="#ff758f" fill-opacity="0.35"/>
                    <path d="M120 168C120 168 50 123 50 73C50 49 69 33 90 33C104 33 116 42 120 53C124 42 136 33 150 33C171 33 190 49 190 73C190 123 120 168 120 168Z"
                          fill="url(#glassHeart)" stroke="#ffc2d1" stroke-width="1.6" stroke-opacity="0.75"/>
                    <path d="M32 104H76L89 78L106 130L123 64L135 114L146 96H208"
                          stroke="#ffe5ec" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Start Assessment  →"):
        st.session_state["go_to_assessment"] = True
        st.rerun()

    st.write("")

    left_col, right_col = st.columns([2.25, 1], gap="large")

    with left_col:
        render_patient_form_and_results("dashboard_patient_form")

    with right_col:
        st.markdown(
            """
            <div class="glass-panel">
                <div class="panel-heading">ℹ️ About This Project</div>
                <p style="font-size:0.83rem;color:#d0d9e8;line-height:1.55;margin:0.45rem 0 0.85rem 0;">
                    A machine learning model that predicts the risk of heart disease using clinical parameters, built with Orange Data Mining.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Learn More  →", use_container_width=True):
            st.session_state["active_page"] = "Model Information"
            st.rerun()

        st.markdown(
            """
            <div class="glass-panel" style="margin-top:0.9rem;">
                <div class="panel-heading">⭐ Key Highlights</div>
                <ul class="highlights-list">
                    <li><span class="tick">✓</span> Logistic Regression Model</li>
                    <li><span class="tick">✓</span> Interactive Dashboard</li>
                    <li><span class="tick">✓</span> Detailed Analysis</li>
                    <li><span class="tick">✓</span> Educational Purpose</li>
                </ul>
            </div>

            <div class="glass-disclaimer">
                <div class="panel-heading" style="color:#fda4af;">⚠️ Disclaimer</div>
                <p style="font-size:0.8rem;color:#e2e8f0;line-height:1.5;margin:0.4rem 0 0 0;">
                    This is an educational demonstration and not a clinical diagnosis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ------------------------------ Page 2: Patient Assessment ------------------------------
elif page == "Patient Assessment":
    st.markdown("## 👤 Patient Assessment")
    st.caption("Complete all 13 clinical parameters to run inference on `heart_model.pkcls`.")
    render_patient_form_and_results("assessment_patient_form")

# ------------------------------ Page 3: Prediction Analytics ------------------------------
elif page == "Prediction Analytics":
    st.markdown("## 📊 Prediction Analytics")
    result = st.session_state.get("last_prediction")
    if not result:
        st.info("No prediction available yet. Run a prediction from **Dashboard** or **Patient Assessment** first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="glass-panel"><div class="panel-heading">Class Probability Distribution</div>', unsafe_allow_html=True)
            st.bar_chart(
                {"Probability": {"Target Class (1)": result["prob"], "Non-Target Class (0)": result["neg_prob"]}},
                height=280,
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="glass-panel"><div class="panel-heading">Input Profile Snapshot</div>', unsafe_allow_html=True)
            st.json(result["values"])
            st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------ Page 4: Model Information ------------------------------
elif page == "Model Information":
    st.markdown("## 🧠 Model Information")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="glass-panel">
                <div class="panel-heading">Model Architecture</div>
                <p style="color:#d0d9e8;font-size:0.88rem;line-height:1.7;margin-top:0.5rem;">
                    <b>Algorithm:</b> Logistic Regression<br>
                    <b>ML Platform:</b> Orange Data Mining<br>
                    <b>Model Artifact:</b> <code>heart_model.pkcls</code><br>
                    <b>Input Features:</b> 13 Clinical & Diagnostic Attributes
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="glass-panel">
                <div class="panel-heading">Output Interpretation</div>
                <p style="color:#d0d9e8;font-size:0.88rem;line-height:1.65;margin-top:0.5rem;">
                    The model computes class probabilities via a logistic sigmoid function over the weighted clinical features.
                    Target class <code>1</code> represents the positive class in the training dataset.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ------------------------------ Page 5: About ------------------------------
else:
    st.markdown("## ℹ️ About HeartIQ")
    st.markdown(
        """
        <div class="glass-panel">
            <div class="panel-heading">Educational ML Demonstration</div>
            <p style="color:#d0d9e8;font-size:0.9rem;line-height:1.65;margin-top:0.5rem;">
                HeartIQ demonstrates how an Orange Data Mining classification model (<code>.pkcls</code>) can be deployed into an interactive web interface.
                It is intended strictly for educational and analytical exploration and must not be used for medical decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
