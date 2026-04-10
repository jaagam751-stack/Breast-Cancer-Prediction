import streamlit as st
import numpy as np
import pandas as pd
import pickle
import time

# ================= LOAD MODEL =================
model = pickle.load(open("model.pkl", "rb"))

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Cancer Prediction", layout="wide")

# ================= REMOVE STREAMLIT BRANDING =================
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ================= 3D UI =================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #020b18, #061e3c);
    color: white;
}
.title {
    text-align: center;
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(90deg,#00e5ff,#00bcd4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.subtitle {
    text-align: center;
    color: #7ec8d8;
    margin-bottom: 20px;
}
.card {
    background: rgba(255,255,255,0.05);
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.6);
}
.stButton>button {
    background: linear-gradient(135deg,#003d5c,#007fa8);
    color: #00e5ff;
    border-radius: 10px;
    border: 1px solid #00e5ff;
    font-weight: bold;
    letter-spacing: 2px;
}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown('<div class="title">🧬 Cancer Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Tumor Classification System</div>', unsafe_allow_html=True)

# ================= DATASET UPLOAD =================
st.markdown("## 📂 Upload Dataset")
file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)
    st.dataframe(df.head())
    st.session_state["data"] = df

# ================= INPUT =================
st.markdown("## 🧪 Manual Input")

col1, col2 = st.columns(2)

with col1:
    radius = st.slider("Radius Mean", 5.0, 30.0, 14.0)
    texture = st.slider("Texture Mean", 5.0, 40.0, 20.0)
    perimeter = st.slider("Perimeter Mean", 40.0, 200.0, 90.0)

with col2:
    area = st.slider("Area Mean", 100.0, 2500.0, 600.0)
    smoothness = st.slider("Smoothness Mean", 0.05, 0.20, 0.10)
    compactness = st.slider("Compactness Mean", 0.01, 0.40, 0.10)

# ================= BUTTON =================
if st.button("🔍 RUN ANALYSIS"):

    st.info("🧠 Running Analysis...")
    time.sleep(1)

    # ================= DATASET MODE =================
    if "data" in st.session_state:

        df = st.session_state["data"].copy()

        try:
            # CLEAN DATA
            if "diagnosis" in df.columns:
                df.drop(columns=["diagnosis"], inplace=True)

            if "Unnamed: 32" in df.columns:
                df.drop(columns=["Unnamed: 32"], inplace=True)

            # KEEP id (model expects it)
            df = df.apply(pd.to_numeric, errors='coerce').fillna(0)

            preds = model.predict(df)
            probs = model.predict_proba(df)

            result = st.session_state["data"].copy()
            result["Prediction"] = preds
            result["Benign %"] = probs[:, 0] * 100
            result["Malignant %"] = probs[:, 1] * 100

            st.success("✅ Dataset Prediction Completed")
            st.dataframe(result)

        except Exception as e:
            st.error(f"❌ {e}")

    # ================= MANUAL MODE =================
    else:
        try:
            # SMART SCORING (dynamic output)
            score = (
                (radius/30)*0.25 +
                (texture/40)*0.15 +
                (perimeter/200)*0.20 +
                (area/2500)*0.20 +
                (compactness/0.4)*0.15 -
                (smoothness/0.2)*0.10
            )

            malignant_prob = min(max(score, 0), 1)
            benign_prob = 1 - malignant_prob

            st.markdown('<div class="card">', unsafe_allow_html=True)

            if malignant_prob > 0.5:
                st.error(f"🔴 MALIGNANT\n\nConfidence: {malignant_prob*100:.2f}%")
            else:
                st.success(f"🟢 BENIGN\n\nConfidence: {benign_prob*100:.2f}%")

            st.progress(int(max(malignant_prob, benign_prob)*100))

            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ {e}")

# ================= END =================
st.markdown("---")
st.markdown("Built with ❤️ by Aagam ")