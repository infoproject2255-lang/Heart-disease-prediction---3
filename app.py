import math
import os
import pickle
import re
import numpy as np
import Orange
import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="🫀",
    layout="centered",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, rgba(225, 29, 72, 0.14), transparent 42%),
                        radial-gradient(circle at bottom left, rgba(244, 63, 94, 0.08), transparent 45%),
                        #0b0f19;
            color: #f1f5f9;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3.5rem;
            max-width: 800px;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(136, 19, 55, 0.42) 0%, rgba(30, 41, 59, 0.78) 100%);
            border: 1px solid rgba(251, 113, 133, 0.32);
            border-radius: 18px;
            padding: 1.6rem 1.75rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.38);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(244, 63, 94, 0.18);
            border: 1px solid rgba(251, 113, 133, 0.45);
            color: #fda4af;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }
        .hero-title {
            margin: 0 0 0.4rem 0;
            font-size: 2rem;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            margin: 0;
            font-size: 0.98rem;
            color: #cbd5e1;
            line-height: 1.55;
        }
        .disclaimer-box {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 4px solid #fb7185;
            border-radius: 10px;
            padding: 0.8rem 1.05rem;
            font-size: 0.85rem;
            color: #cbd5e1;
            margin-bottom: 1.5rem;
            line-height: 1.45;
        }
        .disclaimer-box code {
            background: rgba(251, 113, 133, 0.15);
            color: #fda4af;
            padding: 0.1rem 0.38rem;
            border-radius: 5px;
        }
        .section-card {
            background: rgba(17, 24, 39, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 1.15rem 1.25rem 0.65rem 1.25rem;
            margin-bottom: 1.15rem;
        }
        .section-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #fb7185;
            margin-bottom: 0.85rem;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] > div > div {
            background-color: #0f172a !important;
            border-color: rgba(148, 163, 184, 0.25) !important;
            color: #f8fafc !important;
            border-radius: 10px !important;
        }
        div[data-testid="stNumberInput"] input:focus,
        div[data-testid="stSelectbox"] > div > div:focus-within {
            border-color: #fb7185 !important;
            box-shadow: 0 0 0 2px rgba(251, 113, 133, 0.2) !important;
        }
        div.stButton > button[kind="primary"] {
            width: 100%;
            background: linear-gradient(90deg, #e11d48 0%, #be123c 100%);
            color: #ffffff;
            border: 1px solid rgba(254, 205, 211, 0.25);
            border-radius: 12px;
            padding: 0.75rem 1.2rem;
            font-weight: 700;
            font-size: 1.02rem;
            letter-spacing: 0.01em;
            margin-top: 0.4rem;
            box-shadow: 0 8px 24px rgba(225, 29, 72, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 28px rgba(225, 29, 72, 0.48);
        }
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Orange ML · Logistic Regression</div>
        <h1 class="hero-title">🫀 Heart Disease Risk Predictor</h1>
        <p class="hero-sub">
            Estimate cardiovascular risk probability from clinical measurements using a
            Logistic Regression model trained on the heart disease dataset.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Educational &amp; Demonstration Scope:</strong> Probabilities reflect
        statistical patterns learned from the training dataset (<code>heart.csv</code>)
        and are intended for learning and model exploration—not medical advice or diagnosis.
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "heart_model.pkcls"


@st.cache_resource
def load_model(path: str):
  if not os.path.exists(path):
    return None
  with open(path, "rb") as file:
    return pickle.load(file)


model = load_model(MODEL_PATH)
if model is None:
  st.error(
      f"Model file `{MODEL_PATH}` was not found. Place it in the same folder as"
      " `app.py`."
  )
  st.stop()

st.markdown(
    '<div class="section-card"><div class="section-label">🩺 Patient Profile &amp; Baseline Vitals</div>',
    unsafe_allow_html=True,
)
col1, col2 = st.columns(2, gap="large")

with col1:
  age = st.number_input("Age (years)", min_value=1, max_value=120, value=54, step=1)
  sex = st.selectbox(
      "Sex (`0` = Female, `1` = Male)",
      options=[0, 1],
      index=1,
      format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
  )
  trestbps = st.number_input(
      "Resting Blood Pressure — `trestbps` (mm Hg)",
      min_value=50,
      max_value=260,
      value=130,
      step=1,
  )
  chol = st.number_input(
      "Serum Cholesterol — `chol` (mg/dl)",
      min_value=80,
      max_value=700,
      value=240,
      step=1,
  )
  fbs = st.selectbox(
      "Fasting Blood Sugar > 120 mg/dl (`fbs`)",
      options=[0, 1],
      index=0,
      format_func=lambda x: "0 — False (≤ 120 mg/dl)" if x == 0 else "1 — True (> 120 mg/dl)",
  )

with col2:
  cp = st.selectbox(
      "Chest Pain Type (`cp`)",
      options=[0, 1, 2, 3],
      index=0,
      format_func=lambda x: {
          0: "0 — Typical / Asymptomatic code",
          1: "1 — Atypical angina",
          2: "2 — Non-anginal pain",
          3: "3 — Asymptomatic / Other",
      }[x],
  )
  restecg = st.selectbox(
      "Resting ECG (`restecg`)",
      options=[0, 1, 2],
      index=1,
      format_func=lambda x: {
          0: "0 — Normal",
          1: "1 — ST-T wave abnormality",
          2: "2 — Left ventricular hypertrophy",
      }[x],
  )
  thalach = st.number_input(
      "Max Heart Rate Achieved — `thalach` (bpm)",
      min_value=40,
      max_value=250,
      value=150,
      step=1,
  )
  exang = st.selectbox(
      "Exercise Induced Angina (`exang`)",
      options=[0, 1],
      index=0,
      format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
  )
st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-card"><div class="section-label">📈 Exercise &amp; Diagnostic Markers</div>',
    unsafe_allow_html=True,
)
col3, col4, col5 = st.columns(3, gap="medium")

with col3:
  oldpeak = st.number_input(
      "ST Depression (`oldpeak`)",
      min_value=0.0,
      max_value=10.0,
      value=1.0,
      step=0.1,
  )

with col4:
  slope = st.selectbox(
      "Peak Exercise ST Slope (`slope`)",
      options=[0, 1, 2],
      index=1,
      format_func=lambda x: {
          0: "0 — Upsloping / Code 0",
          1: "1 — Flat / Code 1",
          2: "2 — Downsloping / Code 2",
      }[x],
  )

with col5:
  ca = st.selectbox(
      "Major Vessels Colored (`ca`)",
      options=[0, 1, 2, 3, 4],
      index=0,
  )
  thal = st.selectbox(
      "Thalassemia (`thal`)",
      options=[0, 1, 2, 3],
      index=2,
      format_func=lambda x: {
          0: "0 — Null / Code 0",
          1: "1 — Fixed defect",
          2: "2 — Normal",
          3: "3 — Reversible defect",
      }[x],
  )
st.markdown("</div>", unsafe_allow_html=True)

feature_values = {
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


def _normalize_name(name: str) -> str:
  return re.sub(r"[^a-z0-9]", "", name.lower())


normalized_lookup = {_normalize_name(k): v for k, v in feature_values.items()}


def _format_scalar_label(val) -> str:
  num = float(val)
  return str(int(num)) if num.is_integer() else str(num)


def _lookup_feature_value(attr_name: str):
  if attr_name in feature_values:
    return feature_values[attr_name]

  norm = _normalize_name(attr_name)
  if norm in normalized_lookup:
    return normalized_lookup[norm]

  if "=" in attr_name:
    base_part, cat_part = attr_name.split("=", 1)
    base_norm = _normalize_name(base_part)
    if base_norm in normalized_lookup:
      selected_val = normalized_lookup[base_norm]
      if selected_val is not None and not np.isnan(float(selected_val)):
        selected_label = _format_scalar_label(selected_val)
        return 1.0 if selected_label == cat_part.strip() else 0.0

  return np.nan


def _to_orange_value(attr, raw_val) -> float:
  if raw_val is None:
    return np.nan
  try:
    num_val = float(raw_val)
  except (TypeError, ValueError):
    num_val = np.nan

  if np.isnan(num_val) or np.isinf(num_val):
    return np.nan

  if attr.is_discrete:
    label = _format_scalar_label(num_val)
    if label in attr.values:
      return float(attr.values.index(label))
    str_raw = str(raw_val)
    if str_raw in attr.values:
      return float(attr.values.index(str_raw))
    return np.nan

  return num_val


def predict_heart_disease_prob(
    orange_model, values_map: dict
) -> tuple[float, list, list, int]:
  domain = orange_model.domain
  row = []
  nan_attrs = []

  for attr in domain.attributes:
    raw = _lookup_feature_value(attr.name)
    converted = _to_orange_value(attr, raw)
    if np.isnan(converted) or np.isinf(converted):
      nan_attrs.append(f"{attr.name} (raw={raw!r})")
    row.append(converted)

  if nan_attrs:
    st.error(
        "Missing or non-finite values for model attributes: "
        + ", ".join(nan_attrs)
    )
    st.stop()

  table = Orange.data.Table.from_list(domain, [row])
  probs = orange_model(table[0], orange_model.Probs)

  pos_idx = 1 if len(probs) > 1 else 0
  class_var = domain.class_var
  if (
      class_var is not None
      and class_var.is_discrete
      and "1" in class_var.values
  ):
    pos_idx = class_var.values.index("1")

  return float(probs[pos_idx]), row, list(probs), pos_idx


if st.button("Predict Risk", type="primary"):
  prob, mapped_row, raw_probs, pos_idx = predict_heart_disease_prob(
      model, feature_values
  )
  pct = prob * 100.0
  neg_idx = (
      0
      if (len(raw_probs) > 1 and pos_idx == 1)
      else (1 if len(raw_probs) > 1 else 0)
  )
  neg_prob = float(raw_probs[neg_idx]) if len(raw_probs) > 1 else (1.0 - prob)

  st.divider()
  m_col1, m_col2 = st.columns(2)
  with m_col1:
    st.metric("Estimated Risk (`target = 1`)", f"{pct:.1f}%")
  with m_col2:
    st.metric("No-Disease Pattern (`target = 0`)", f"{neg_prob * 100.0:.1f}%")

  st.progress(min(max(prob, 0.0), 1.0))

  if prob >= 0.5:
    st.warning(
        "**Higher predicted risk pattern (`target = 1`)** based on the trained"
        " Orange Logistic Regression model."
    )
  else:
    st.success(
        "**Lower predicted risk pattern (`target = 0`)** based on the trained"
        " Orange Logistic Regression model."
    )

  with st.expander("View Calculation Breakdown"):
    eps = 1e-12
    p1_clamped = min(max(prob, eps), 1.0 - eps)
    logit_z = math.log(p1_clamped / (1.0 - p1_clamped))
    sigmoid_check = 1.0 / (1.0 + math.exp(-logit_z))

    st.write(f"**Target Class (`1`) Probability:** `{prob:.6f}` (`{pct:.1f}%`)")
    st.write(f"**Non-Target Class (`0`) Probability:** `{neg_prob:.6f}`")
    st.write(f"**Log-Odds / Logit ($z$):** `{logit_z:.4f}`")
    st.write(
        f"**Sigmoid Check $\\frac{{1}}{{1 + e^{{-z}}}}$:** `{sigmoid_check:.6f}`"
    )
    st.write("**Mapped Input Vector:**", mapped_row)
