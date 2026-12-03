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
