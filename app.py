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
        --glass-bg: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.085) 0%,
            rgba(255, 255, 255, 0.025) 55%,
            rgba(244, 92, 124, 0.045) 100%
        );
        --glass-border: rgba(255, 255, 255, 0.16);
        --glass-rim: inset 0 1px 0 rgba(255, 255, 255, 0.24), inset 0 -1px 0 rgba(255, 255, 255, 0.04);
        --glass-shadow: 0 20px 48px rgba(0, 0, 0, 0.45);
        --rose: #f2687e;
        --text: #f8fafc;
        --muted: #9aa7bd;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--text);
    }

    /* Atmospheric dark crimson & navy glass background */
    .stApp {
        background:
            radial-gradient(ellipse 55% 48% at 68% 22%, rgba(225, 48, 82, 0.34) 0%, rgba(120, 20, 46, 0.14) 55%, transparent 78%),
            radial-gradient(ellipse 46% 42% at 90% 78%, rgba(175, 42, 74, 0.22) 0%, transparent 72%),
            radial-gradient(ellipse 52% 45% at 22% 85%, rgba(30, 62, 126, 0.28) 0%, transparent 72%),
            linear-gradient(155deg, #070912 0%, #0d1221 48%, #160c18 100%);
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        max-width: 1460px;
        padding-top: 1.1rem;
        padding-bottom: 3rem;
    }

    /* ---------------- Sidebar ---------------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            rgba(255, 255, 255, 0.065) 0%,
            rgba(15, 19, 33, 0.68) 55%,
            rgba(244, 92, 124, 0.05) 100%
        ) !important;
        backdrop-filter: blur(28px) saturate(165%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(165%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: 12px 0 40px rgba(0, 0, 0, 0.48);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.05rem;
    }

    .brand-box {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 0.25rem 0.35rem 1.25rem 0.35rem;
    }
    .brand-logo {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: linear-gradient(135deg, rgba(242, 104, 126, 0.35), rgba(255, 255, 255, 0.06));
        border: 1px solid rgba(255, 165, 180, 0.45);
        box-shadow: var(--glass-rim), 0 8px 22px rgba(242, 104, 126, 0.26);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
    }
    .brand-title {
        font-size: 1.38rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .brand-sub {
        font-size: 0.64rem;
        color: var(--muted);
        margin-top: 2px;
    }

    div[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.4rem;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 13px;
        padding: 0.62rem 0.9rem !important;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(255, 255, 255, 0.1);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(
            95deg,
            rgba(242, 104, 126, 0.48) 0%,
            rgba(242, 104, 126, 0.2) 72%,
            rgba(255, 255, 255, 0.04) 100%
        ) !important;
        border: 1px solid rgba(255, 165, 180, 0.42) !important;
        box-shadow: var(--glass-rim), 0 8px 22px rgba(242, 104, 126, 0.22);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        color: #f1f5f9 !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    .sidebar-widget {
        margin-top: 2.2rem;
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        box-shadow: var(--glass-rim), 0 14px 32px rgba(0, 0, 0, 0.36);
        backdrop-filter: blur(22px) saturate(155%);
        border-radius: 18px;
        padding: 0.95rem 1rem;
    }

    /* ---------------- Hero Card ---------------- */
    .hero-card {
        position: relative;
        border-radius: 26px;
        padding: 2rem 2.4rem;
        margin-bottom: 1.2rem;
        background:
            radial-gradient(circle at 74% 48%, rgba(242, 68, 102, 0.36), rgba(242, 68, 102, 0.06) 54%, transparent 76%),
            linear-gradient(135deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.02) 100%);
        border: 1px solid rgba(255, 255, 255, 0.17);
        box-shadow: var(--glass-rim), 0 26px 65px rgba(0, 0, 0, 0.48);
        backdrop-filter: blur(26px) saturate(165%);
        -webkit-backdrop-filter: blur(26px) saturate(165%);
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero-copy {
        max-width: 540px;
        z-index: 2;
    }
    .hero-heading {
        font-size: clamp(2.1rem, 3.5vw, 3.15rem);
        font-weight: 700;
        line-height: 1.12;
        letter-spacing: -0.03em;
        margin: 0 0 0.65rem 0;
        color: #ffffff;
    }
    .hero-heading .pink {
        color: #f48b9c;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.96rem;
        line-height: 1.5;
        margin: 0;
    }
    .orange-badge {
        position: absolute;
        top: 16px;
        right: 20px;
        z-index: 3;
        background: rgba(14, 18, 30, 0.58);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: var(--glass-rim);
        border-radius: 999px;
        padding: 0.34rem 0.85rem;
        font-size: 0.74rem;
        color: #f1f5f9;
        display: flex;
        align-items: center;
        gap: 7px;
    }
    .dot-orange {
        width: 11px;
        height: 11px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #ffc266, #f97316 70%, #c2410c);
        display: inline-block;
    }
    .dot-green {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #4ade80;
        box-shadow: 0 0 8px #4ade80;
        display: inline-block;
    }

    /* ---------------- Floating Glass Cards & Input Tiles ---------------- */
    .glass-card {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        box-shadow: var(--glass-rim), var(--glass-shadow);
        backdrop-filter: blur(24px) saturate(160%);
        -webkit-backdrop-filter: blur(24px) saturate(160%);
        border-radius: 20px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.95rem;
        transition: border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(255, 255, 255, 0.25);
    }

    .card-title-row {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.98rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.15rem;
    }
    .card-desc {
        font-size: 0.74rem;
        color: var(--muted);
        margin-bottom: 0.9rem;
    }

    div[data-testid="stForm"] {
        background: linear-gradient(
            155deg,
            rgba(255, 255, 255, 0.065) 0%,
            rgba(255, 255, 255, 0.02) 100%
        ) !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: var(--glass-rim), 0 22px 55px rgba(0, 0, 0, 0.45) !important;
        backdrop-filter: blur(26px) saturate(160%) !important;
        -webkit-backdrop-filter: blur(26px) saturate(160%) !important;
        border-radius: 24px !important;
        padding: 1.3rem 1.4rem !important;
    }

    div[data-testid="stNumberInput"],
    div[data-testid="stSelectbox"] {
        background: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.075) 0%,
            rgba(255, 255, 255, 0.02) 100%
        ) !important;
        border: 1px solid rgba(255, 255, 255, 0.13) !important;
        box-shadow: var(--glass-rim), 0 10px 24px rgba(0, 0, 0, 0.28) !important;
        backdrop-filter: blur(18px) !important;
        border-radius: 15px !important;
        padding: 0.55rem 0.72rem 0.6rem 0.72rem !important;
        margin-bottom: 0.35rem !important;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    div[data-testid="stNumberInput"]:hover,
    div[data-testid="stSelectbox"]:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 165, 180, 0.32) !important;
    }

    div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label p {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: #f8fafc !important;
    }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div > div {
        background: rgba(10, 13, 24, 0.45) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 9px !important;
        font-size: 0.82rem !important;
    }

    /* Pill CTA Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(
            95deg,
            rgba(242, 104, 126, 0.88) 0%,
            rgba(205, 70, 96, 0.88) 100%
        ) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 195, 206, 0.45) !important;
        box-shadow: var(--glass-rim), 0 12px 28px rgba(232, 85, 115, 0.34) !important;
        backdrop-filter: blur(14px) !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.55rem 1.4rem !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 220, 226, 0.72) !important;
        box-shadow: var(--glass-rim), 0 16px 36px rgba(242, 104, 126, 0.48) !important;
    }

    .highlights {
        list-style: none;
        padding: 0;
        margin: 0.45rem 0 0 0;
    }
    .highlights li {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.81rem;
        color: #dce4f2;
        margin-bottom: 0.45rem;
    }
    .highlights .check {
        color: #f48b9c;
        font-weight: 700;
    }

    .disclaimer-glass {
        background: linear-gradient(
            145deg,
            rgba(242, 104, 126, 0.14) 0%,
            rgba(34, 18, 28, 0.55) 100%
        );
        border: 1px solid rgba(242, 104, 126, 0.32);
        box-shadow: var(--glass-rim), 0 16px 36px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(22px);
        border-radius: 18px;
        padding: 1.05rem 1.2rem;
    }

    /* Probability Gauge */
    .gauge-wrap { display:flex; align-items:center; justify-content:center; padding:0.9rem 0; }
    .gauge {
        width: 190px; height: 190px; border-radius: 50%;
        display:flex; align-items:center; justify-content:center;
        background: conic-gradient(#f2687e var(--pct), rgba(255,255,255,0.09) 0);
        position:relative;
        box-shadow: 0 0 36px rgba(242, 104, 126, 0.25);
    }
    .gauge:before {
        content:""; position:absolute; inset:14px; border-radius:50%;
        background:rgba(15, 19, 33, 0.86);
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
        <div class="brand-box">
            <div class="brand-logo">🫀</div>
            <div>
                <div class="brand-title">HeartIQ</div>
                <div class="brand-sub">Cardiovascular Risk Analytics</div>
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
        '<span style="color:#4ade80;font-size:0.73rem;">● Orange Model Ready</span>'
        if model is not None
        else '<span style="color:#f87171;font-size:0.73rem;">● heart_model.pkcls Missing</span>'
    )

    st.markdown(
        f"""
        <div class="sidebar-widget">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;color:#f48b9c;font-size:0.85rem;">
                <span>💓 〰️〰️</span>
                <span>❤️</span>
            </div>
            <div style="font-size:0.82rem;font-weight:600;color:#f1f5f9;line-height:1.35;">
                AI for a<br>Healthier Tomorrow
            </div>
            <div style="margin-top:0.6rem;padding-top:0.5rem;border-top:1px solid rgba(255,255,255,0.1);">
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
            <div class="card-title-row">👤 Patient Input</div>
            <div class="card-desc">Enter the patient details below</div>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: Age | Gender | Chest Pain Type
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("📅 Age — Enter age (years)", 1, 120, 54, 1)
        with c2:
            sex = st.selectbox(
                "⚥ Gender — Select gender",
                [0, 1],
                format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
            )
        with c3:
            cp = st.selectbox(
                "💓 Chest Pain Type — Select type",
                [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "0 — Typical Angina",
                    1: "1 — Atypical Angina",
                    2: "2 — Non-anginal Pain",
                    3: "3 — Asymptomatic",
                }[x],
            )

        # Row 2: Resting Blood Pressure | Cholesterol | Fasting Blood Sugar
        c1, c2, c3 = st.columns(3)
        with c1:
            trestbps = st.number_input("🩸 Resting Blood Pressure — Enter value (mm Hg)", 50, 260, 130, 1)
        with c2:
            chol = st.number_input("🧪 Cholesterol — Enter value (mg/dl)", 80, 700, 240, 1)
        with c3:
            fbs = st.selectbox(
                "🍬 Fasting Blood Sugar — Enter value (mg/dl)",
                [0, 1],
                format_func=lambda x: "0 — ≤ 120 mg/dl" if x == 0 else "1 — > 120 mg/dl",
            )

        # Row 3: Resting ECG | Max Heart Rate | Exercise Induced Angina
        c1, c2, c3 = st.columns(3)
        with c1:
            restecg = st.selectbox(
                "📈 Resting ECG — Select result",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "0 — Normal",
                    1: "1 — ST-T Abnormality",
                    2: "2 — LV Hypertrophy",
                }[x],
            )
        with c2:
            thalach = st.number_input("❤️ Max Heart Rate — Enter value (bpm)", 40, 250, 150, 1)
        with c3:
            exang = st.selectbox(
                "🏃 Exercise Induced Angina — Select option",
                [0, 1],
                format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
            )

        # Row 4: Oldpeak | Slope | Thalassemia
        c1, c2, c3 = st.columns(3)
        with c1:
            oldpeak = st.number_input("📉 Oldpeak — Enter value", 0.0, 10.0, 1.0, 0.1)
        with c2:
            slope = st.selectbox(
                "📐 Slope — Select slope",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "0 — Upsloping",
                    1: "1 — Flat",
                    2: "2 — Downsloping",
                }[x],
            )
        with c3:
            thal = st.selectbox(
                "🧬 Thalassemia — Select option",
                [0, 1, 2, 3],
                index=2,
                format_func=lambda x: {
                    0: "0 — Null / Normal",
                    1: "1 — Fixed Defect",
                    2: "2 — Normal",
                    3: "3 — Reversible Defect",
                }[x],
            )

        # Row 5: Major Vessels Coloured (13th attribute required by model)
        c1, c2, c3 = st.columns(3)
        with c1:
            ca = st.selectbox(
                "🔬 Major Vessels Coloured (ca)",
                [0, 1, 2, 3, 4],
            )

        st.write("")
        b1, b2, b3 = st.columns([1.15, 1.2, 1.15])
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
        st.markdown('<div class="glass-card" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.markdown('<div class="card-title-row">📊 Model Risk Prediction Output</div>', unsafe_allow_html=True)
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
        <div class="hero-card">
            <div class="orange-badge">
                <span>Powered by Orange</span>
                <span class="dot-orange"></span>
                <span class="dot-green"></span>
            </div>
            <div class="hero-copy">
                <h1 class="hero-heading">Your <span class="pink">Heart.</span><br><span class="pink">Our Analysis.</span></h1>
                <p class="hero-subtitle">Advanced Machine Learning for Cardiovascular Risk Prediction</p>
            </div>
            <div style="z-index:1;">
                <svg width="265" height="205" viewBox="0 0 270 210" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <radialGradient id="crimsonAura" cx="50%" cy="50%" r="50%">
                            <stop offset="0%" stop-color="#ff3b63" stop-opacity="0.72"/>
                            <stop offset="52%" stop-color="#b5173b" stop-opacity="0.28"/>
                            <stop offset="100%" stop-color="#ff3b63" stop-opacity="0"/>
                        </radialGradient>
                        <linearGradient id="heartGrad" x1="65" y1="25" x2="205" y2="180" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#ff9ebb"/>
                            <stop offset="45%" stop-color="#dc264b"/>
                            <stop offset="100%" stop-color="#690d22"/>
                        </linearGradient>
                    </defs>
                    <circle cx="145" cy="105" r="102" fill="url(#crimsonAura)"/>
                    <!-- Red blood cell accents -->
                    <ellipse cx="52" cy="72" rx="15" ry="9" transform="rotate(-24 52 72)" fill="#e11d48" fill-opacity="0.65" stroke="#fda4af" stroke-width="1"/>
                    <ellipse cx="46" cy="138" rx="12" ry="7.5" transform="rotate(18 46 138)" fill="#be123c" fill-opacity="0.55"/>
                    <ellipse cx="222" cy="142" rx="13" ry="8" transform="rotate(22 222 142)" fill="#e11d48" fill-opacity="0.55"/>
                    <!-- Vessels -->
                    <path d="M114 58V28C114 23 122 23 122 28V56" stroke="#ff758f" stroke-width="8" stroke-linecap="round"/>
                    <path d="M132 58V20C132 15 141 15 141 20V58" stroke="#fb7185" stroke-width="9" stroke-linecap="round"/>
                    <path d="M150 62V30C150 25 158 25 158 30V65" stroke="#e11d48" stroke-width="8" stroke-linecap="round"/>
                    <!-- Heart chambers -->
                    <path d="M135 176C135 176 62 128 62 76C62 52 80 36 102 36C116 36 128 44 135 55C142 44 154 36 168 36C190 36 208 52 208 76C208 128 135 176 135 176Z"
                          fill="url(#heartGrad)" stroke="#ffc2d1" stroke-width="1.5" stroke-opacity="0.7"/>
                    <path d="M135 55C130 85 145 115 135 174" stroke="#590a1c" stroke-width="2.5" stroke-opacity="0.55"/>
                    <!-- Pulse line -->
                    <path d="M35 110H82L95 84L113 136L131 68L144 118L156 100H235"
                          stroke="#ffe4e9" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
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
            <div class="glass-card">
                <div class="card-title-row">ℹ️ About This Project</div>
                <p style="font-size:0.81rem;color:#cbd5e1;line-height:1.55;margin:0.4rem 0 0.8rem 0;">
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
            <div class="glass-card" style="margin-top:0.85rem;">
                <div class="card-title-row">⭐ Key Highlights</div>
                <ul class="highlights">
                    <li><span class="check">✓</span> Logistic Regression Model</li>
                    <li><span class="check">✓</span> Interactive Dashboard</li>
                    <li><span class="check">✓</span> Detailed Analysis</li>
                    <li><span class="check">✓</span> Educational Purpose</li>
                </ul>
            </div>

            <div class="disclaimer-glass">
                <div class="card-title-row" style="color:#fda4af;">⚠️ Disclaimer</div>
                <p style="font-size:0.79rem;color:#e2e8f0;line-height:1.48;margin:0.35rem 0 0 0;">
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
            st.markdown('<div class="glass-card"><div class="card-title-row">Class Probability Distribution</div>', unsafe_allow_html=True)
            st.bar_chart(
                {"Probability": {"Target Class (1)": result["prob"], "Non-Target Class (0)": result["neg_prob"]}},
                height=280,
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="glass-card"><div class="card-title-row">Input Profile Snapshot</div>', unsafe_allow_html=True)
            st.json(result["values"])
            st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------ Page 4: Model Information ------------------------------
elif page == "Model Information":
    st.markdown("## 🧠 Model Information")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title-row">Model Architecture</div>
                <p style="color:#cbd5e1;font-size:0.86rem;line-height:1.7;margin-top:0.45rem;">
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
            <div class="glass-card">
                <div class="card-title-row">Output Interpretation</div>
                <p style="color:#cbd5e1;font-size:0.86rem;line-height:1.65;margin-top:0.45rem;">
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
        <div class="glass-card">
            <div class="card-title-row">Educational ML Demonstration</div>
            <p style="color:#cbd5e1;font-size:0.88rem;line-height:1.65;margin-top:0.45rem;">
                HeartIQ demonstrates how an Orange Data Mining classification model (<code>.pkcls</code>) can be deployed into an interactive web interface.
                It is intended strictly for educational and analytical exploration and must not be used for medical decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
