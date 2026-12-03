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

# ------------------------------ Custom Glassmorphic Styling ------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-dark: #0b0e17;
        --glass-bg: rgba(25, 28, 43, 0.52);
        --glass-border: rgba(255, 255, 255, 0.11);
        --input-bg: rgba(16, 19, 31, 0.65);
        --coral: #f26a7e;
        --coral-glow: rgba(242, 106, 126, 0.35);
        --text-main: #f8fafc;
        --text-muted: #94a3b8;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--text-main);
    }

    .stApp {
        background:
            radial-gradient(circle at 68% 24%, rgba(215, 58, 86, 0.28) 0%, rgba(120, 28, 52, 0.12) 32%, transparent 60%),
            radial-gradient(circle at 15% 80%, rgba(30, 58, 110, 0.25) 0%, transparent 50%),
            linear-gradient(135deg, #090c15 0%, #111526 50%, #19101c 100%);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    /* ---------------- Sidebar ---------------- */
    [data-testid="stSidebar"] {
        background: rgba(14, 17, 28, 0.78) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid var(--glass-border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 0.4rem 0.4rem 1.4rem 0.4rem;
    }
    .brand-icon {
        width: 40px;
        height: 40px;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(242, 106, 126, 0.25), rgba(242, 106, 126, 0.08));
        border: 1px solid rgba(242, 106, 126, 0.45);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        box-shadow: 0 0 18px rgba(242, 106, 126, 0.25);
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.1;
    }
    .brand-sub {
        font-size: 0.65rem;
        color: var(--text-muted);
        letter-spacing: 0.04em;
    }

    /* Sidebar Radio Navigation */
    div[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.45rem;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 12px;
        padding: 0.65rem 0.9rem !important;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.05);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    div[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(242, 106, 126, 0.42), rgba(242, 106, 126, 0.16)) !important;
        border: 1px solid rgba(242, 106, 126, 0.45) !important;
        box-shadow: 0 6px 20px rgba(242, 106, 126, 0.18);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #e2e8f0 !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    .sidebar-footer-card {
        margin-top: 2.5rem;
        background: rgba(26, 30, 48, 0.65);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 1rem;
    }
    .pulse-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
        color: var(--coral);
        font-size: 0.85rem;
    }

    /* ---------------- Top Badge & Hero ---------------- */
    .hero-wrapper {
        position: relative;
        border-radius: 24px;
        padding: 2.2rem 2.6rem;
        margin-bottom: 1.4rem;
        background:
            radial-gradient(circle at 75% 45%, rgba(242, 85, 115, 0.35), rgba(30, 22, 42, 0.72) 55%),
            rgba(18, 22, 36, 0.65);
        border: 1px solid var(--glass-border);
        backdrop-filter: blur(18px);
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero-content {
        max-width: 560px;
        z-index: 2;
    }
    .hero-title {
        font-size: clamp(2.1rem, 3.6vw, 3.25rem);
        font-weight: 700;
        line-height: 1.12;
        letter-spacing: -0.03em;
        margin: 0 0 0.75rem 0;
        color: #ffffff;
    }
    .hero-title span {
        color: #f48c9c;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 1rem;
        line-height: 1.55;
        margin-bottom: 1.4rem;
    }
    .orange-pill {
        position: absolute;
        top: 18px;
        right: 22px;
        background: rgba(15, 19, 32, 0.72);
        border: 1px solid var(--glass-border);
        border-radius: 999px;
        padding: 0.38rem 0.9rem;
        font-size: 0.76rem;
        color: #e2e8f0;
        display: flex;
        align-items: center;
        gap: 8px;
        z-index: 3;
    }
    .orange-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: linear-gradient(135deg, #ff9f1c, #ff5400);
        display: inline-block;
    }
    .green-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 8px #22c55e;
        display: inline-block;
    }

    /* ---------------- Glass Cards ---------------- */
    .glass-card {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        backdrop-filter: blur(18px);
        border-radius: 20px;
        padding: 1.35rem 1.45rem;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.25);
        margin-bottom: 1rem;
    }
    .card-header {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.2rem;
    }
    .card-sub {
        font-size: 0.78rem;
        color: var(--text-muted);
        margin-bottom: 1rem;
    }

    /* Input Tile Wrapper Styling */
    div[data-testid="stForm"] {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        backdrop-filter: blur(18px);
        border-radius: 22px;
        padding: 1.5rem 1.6rem;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.28);
    }

    div[data-testid="stNumberInput"], div[data-testid="stSelectbox"] {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 0.55rem 0.75rem 0.65rem 0.75rem;
        margin-bottom: 0.35rem;
    }

    div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label p {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #f1f5f9 !important;
    }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div > div {
        background: rgba(11, 14, 24, 0.65) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 9px !important;
        font-size: 0.84rem !important;
    }

    div[data-testid="stNumberInput"] input:focus,
    div[data-testid="stSelectbox"] > div > div:focus-within {
        border-color: var(--coral) !important;
        box-shadow: 0 0 0 2px rgba(242, 106, 126, 0.22) !important;
    }

    /* Buttons */
    div.stButton > button, div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(95deg, #e85d75 0%, #c94b65 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 182, 193, 0.35) !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        padding: 0.62rem 1.5rem !important;
        box-shadow: 0 10px 28px rgba(232, 93, 117, 0.32) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 34px rgba(232, 93, 117, 0.45) !important;
    }

    /* Right Column Highlights List */
    .check-list {
        list-style: none;
        padding: 0;
        margin: 0.6rem 0 0 0;
    }
    .check-list li {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 0.84rem;
        color: #cbd5e1;
        margin-bottom: 0.5rem;
    }
    .check-mark {
        color: #f48c9c;
        font-weight: 700;
    }

    .disclaimer-box {
        background: rgba(35, 22, 34, 0.65);
        border: 1px solid rgba(242, 106, 126, 0.28);
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
    }

    /* Gauge */
    .gauge-wrap { display:flex; align-items:center; justify-content:center; padding:1rem 0; }
    .gauge {
        width: 195px; height: 195px; border-radius: 50%;
        display:flex; align-items:center; justify-content:center;
        background: conic-gradient(#f26a7e var(--pct), rgba(255,255,255,0.08) 0);
        position:relative;
        box-shadow: 0 0 35px rgba(242, 106, 126, 0.22);
    }
    .gauge:before {
        content:""; position:absolute; inset:14px; border-radius:50%;
        background:#121626; border:1px solid rgba(255,255,255,0.1);
    }
    .gauge-inner { position:relative; text-align:center; }
    .gauge-number { color:#fff; font-size:2.2rem; font-weight:800; line-height:1.1; }
    .gauge-caption { color:#94a3b8; font-size:0.7rem; letter-spacing:0.12em; text-transform:uppercase; margin-top:0.3rem; }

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
        <div class="sidebar-brand">
            <div class="brand-icon">🫀</div>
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
        '<span style="color:#4ade80;font-size:0.75rem;">● Orange Model Ready</span>'
        if model is not None
        else '<span style="color:#f87171;font-size:0.75rem;">● heart_model.pkcls Missing</span>'
    )

    st.markdown(
        f"""
        <div class="sidebar-footer-card">
            <div class="pulse-row">
                <span>💓 〰️〰️</span>
                <span>❤️</span>
            </div>
            <div style="font-size:0.82rem; font-weight:600; color:#f1f5f9; line-height:1.35;">
                AI for a<br>Healthier Tomorrow
            </div>
            <div style="margin-top:0.65rem; padding-top:0.55rem; border-top:1px solid rgba(255,255,255,0.08);">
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
            <div class="card-header">👤 Patient Input</div>
            <div class="card-sub">Enter the patient clinical parameters below</div>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: Age | Gender | Chest Pain Type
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

        # Row 2: Resting BP | Cholesterol | Fasting Blood Sugar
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

        # Row 3: Resting ECG | Max Heart Rate | Exercise Induced Angina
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

        # Row 4: Oldpeak | Slope | Thalassemia
        r4c1, r4c2, r4c3 = st.columns(3)
        with r4c1:
            oldpeak = st.number_input("📉 Oldpeak (ST Depression)", 0.0, 10.0, 1.0, 0.1)
        with r4c2:
            slope = st.selectbox(
                "📐 Peak Exercise ST Slope",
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

        # Row 5: Major Vessels Colored (13th attribute required by model)
        r5c1, r5c2, r5c3 = st.columns(3)
        with r5c1:
            ca = st.selectbox(
                "🔬 Major Vessels Coloured (ca)",
                [0, 1, 2, 3, 4],
            )

        st.write("")
        btn_col1, btn_col2, btn_col3 = st.columns([1, 1.4, 1])
        with btn_col2:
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
        st.markdown('<div class="card-header">📊 Model Risk Prediction Output</div>', unsafe_allow_html=True)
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
        <div class="hero-wrapper">
            <div class="orange-pill">
                <span>Powered by Orange</span>
                <span class="orange-dot"></span>
                <span class="green-dot"></span>
            </div>
            <div class="hero-content">
                <h1 class="hero-title">Your <span>Heart.</span><br><span>Our Analysis.</span></h1>
                <p class="hero-sub">Advanced Machine Learning for Cardiovascular Risk Prediction</p>
            </div>
            <div style="z-index:1; opacity:0.9;">
                <svg width="230" height="190" viewBox="0 0 240 200" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <radialGradient id="heartGlow" cx="50%" cy="50%" r="50%">
                            <stop offset="0%" stop-color="#ff5e7e" stop-opacity="0.75"/>
                            <stop offset="65%" stop-color="#b82946" stop-opacity="0.35"/>
                            <stop offset="100%" stop-color="#ff5e7e" stop-opacity="0"/>
                        </radialGradient>
                        <linearGradient id="heartBody" x1="40" y1="20" x2="190" y2="180" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#ff8da1"/>
                            <stop offset="50%" stop-color="#e63956"/>
                            <stop offset="100%" stop-color="#7a162c"/>
                        </linearGradient>
                    </defs>
                    <circle cx="125" cy="100" r="95" fill="url(#heartGlow)"/>
                    <path d="M120 168C120 168 52 124 52 74C52 50 70 34 91 34C105 34 116 42 120 52C124 42 135 34 149 34C170 34 188 50 188 74C188 124 120 168 120 168Z"
                          fill="url(#heartBody)" stroke="#ffb3c1" stroke-width="1.5" stroke-opacity="0.6"/>
                    <path d="M35 104H78L90 80L106 128L122 68L134 112L144 96H205"
                          stroke="#ffd6de" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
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

    main_left, main_right = st.columns([2.25, 1], gap="large")

    with main_left:
        render_patient_form_and_results("dashboard_patient_form")

    with main_right:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header">ℹ️ About This Project</div>
                <p style="font-size:0.84rem; color:#cbd5e1; line-height:1.55; margin-top:0.5rem;">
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
            <div class="glass-card" style="margin-top:0.9rem;">
                <div class="card-header">⭐ Key Highlights</div>
                <ul class="check-list">
                    <li><span class="check-mark">✓</span> Logistic Regression Model</li>
                    <li><span class="check-mark">✓</span> Interactive Dashboard</li>
                    <li><span class="check-mark">✓</span> Detailed Analysis</li>
                    <li><span class="check-mark">✓</span> Educational Purpose</li>
                </ul>
            </div>

            <div class="disclaimer-box">
                <div class="card-header" style="color:#fca5a5;">⚠️ Disclaimer</div>
                <p style="font-size:0.81rem; color:#cbd5e1; line-height:1.5; margin:0.4rem 0 0 0;">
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
            st.markdown('<div class="glass-card"><div class="card-header">Class Probability Distribution</div>', unsafe_allow_html=True)
            st.bar_chart(
                {"Probability": {"Target Class (1)": result["prob"], "Non-Target Class (0)": result["neg_prob"]}},
                height=280,
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="glass-card"><div class="card-header">Input Profile Snapshot</div>', unsafe_allow_html=True)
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
                <div class="card-header">Model Architecture</div>
                <p style="color:#cbd5e1; font-size:0.88rem; line-height:1.7;">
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
                <div class="card-header">Output Interpretation</div>
                <p style="color:#cbd5e1; font-size:0.88rem; line-height:1.65;">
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
            <div class="card-header">Educational ML Demonstration</div>
            <p style="color:#cbd5e1; font-size:0.9rem; line-height:1.65;">
                HeartIQ demonstrates how an Orange Data Mining classification model (<code>.pkcls</code>) can be deployed into an interactive web interface.
                It is intended strictly for educational and analytical exploration and must not be used for medical decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
