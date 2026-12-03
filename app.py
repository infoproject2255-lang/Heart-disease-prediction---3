.stApp {
    background:
        radial-gradient(circle at 15% 20%,
            rgba(230, 65, 105, 0.18), transparent 35%),
        radial-gradient(circle at 85% 75%,
            rgba(90, 110, 180, 0.20), transparent 40%),
        #080D19;
    color: #F8FAFC;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero-card,
.section-card {
    background: rgba(255, 255, 255, 0.075);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 24px;
    box-shadow:
        0 15px 45px rgba(0, 0, 0, 0.25),
        inset 0 1px 0 rgba(255, 255, 255, 0.12);
}

.hero-card {
    padding: 2.5rem;
    margin-bottom: 1.5rem;
}

.section-card {
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.hero-title {
    color: white;
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -1.5px;
}

.hero-sub {
    color: #C5CCDA;
    font-size: 1rem;
    line-height: 1.7;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 18px;
    padding: 1.2rem;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #F36B89, #B83D70);
    color: white;
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 16px;
    padding: 0.8rem 1.5rem;
    font-weight: 700;
    transition: all 0.25s ease;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 30px rgba(243,107,137,0.3);
}
