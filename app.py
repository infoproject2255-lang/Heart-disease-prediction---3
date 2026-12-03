import math
import os
import pickle
import re
import numpy as np
import Orange
import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="centered",
)

st.title("Heart Disease Risk Predictor")
st.write(
    "Enter clinical values below to estimate heart disease risk probability based"
    " on statistical patterns learned from the training dataset."
)
st.caption(
    "Disclaimer: This app is built for educational and demonstration purposes"
    " using a trained model (`heart_model.pkcls`) and does not provide"
    " medical advice or clinical diagnosis."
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

col1, col2 = st.columns(2)

with col1:
  age = st.number_input("Age", min_value=1, max_value=120, value=54, step=1)
  sex = st.selectbox("Sex (0 = Female, 1 = Male)", options=[0, 1], index=1)
  cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], index=0)
  trestbps = st.number_input(
      "Resting Blood Pressure (trestbps)",
      min_value=50,
      max_value=260,
      value=130,
      step=1,
  )
  chol = st.number_input(
      "Serum Cholesterol (chol)",
      min_value=80,
      max_value=700,
      value=240,
      step=1,
  )
  fbs = st.selectbox(
      "Fasting Blood Sugar > 120 mg/dl (fbs)", options=[0, 1], index=0
  )
  restecg = st.selectbox("Resting ECG (restecg)", options=[0, 1, 2], index=1)

with col2:
  thalach = st.number_input(
      "Max Heart Rate Achieved (thalach)",
      min_value=40,
      max_value=250,
      value=150,
      step=1,
  )
  exang = st.selectbox(
      "Exercise Induced Angina (exang)", options=[0, 1], index=0
  )
  oldpeak = st.number_input(
      "ST Depression (oldpeak)",
      min_value=0.0,
      max_value=10.0,
      value=1.0,
      step=0.1,
  )
  slope = st.selectbox(
      "Slope of Peak Exercise ST (slope)", options=[0, 1, 2], index=1
  )
  ca = st.selectbox("Major Vessels Colored (ca)", options=[0, 1, 2, 3, 4], index=0)
  thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3], index=2)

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

  st.metric("Estimated Heart Disease Probability", f"{pct:.1f}%")
  if prob >= 0.5:
    st.warning(
        "Higher predicted risk pattern (`target = 1`) based on the trained"
        " Orange model."
    )
  else:
    st.success(
        "Lower predicted risk pattern (`target = 0`) based on the trained"
        " Orange model."
    )

  with st.expander("View Calculation Breakdown"):
    eps = 1e-12
    p1_clamped = min(max(prob, eps), 1.0 - eps)
    logit_z = math.log(p1_clamped / (1.0 - p1_clamped))
    sigmoid_check = 1.0 / (1.0 + math.exp(-logit_z))

    st.write(f"**Target Class (`1`) Probability:** `{prob:.6f}` (`{pct:.1f}%`)")
    if len(raw_probs) > 1:
      neg_idx = 0 if pos_idx == 1 else 1
      st.write(f"**Other Class Probability:** `{float(raw_probs[neg_idx]):.6f}`")
    st.write(f"**Log-Odds / Logit ($z$):** `{logit_z:.4f}`")
    st.write(f"**Sigmoid Check $\\frac{{1}}{{1 + e^{{-z}}}}$:** `{sigmoid_check:.6f}`")
    st.write("**Mapped Input Vector:**", mapped_row)
