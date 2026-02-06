import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Graduate Admission Prediction System",
    page_icon="🎓",
    layout="centered"
)

st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #ffe6f2, #ffffff);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        text-align: center;
        color: #c2185b;
        font-size: 40px;
        font-weight: 700;
        margin-bottom: 0.2rem;
        font-family: "Segoe UI", sans-serif;
    }

    .sub-title {
        text-align: center;
        color: #555;
        font-size: 16px;
        margin-bottom: 2rem;
    }

    .card {
        background: #ffffff;
        padding: 1.8rem 2.2rem;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.06);
        border: 1px solid #f8bbd0;
    }

    label, .stRadio label {
        font-weight: 600 !important;
        color: #c2185b !important;
    }

    .stButton button {
        background: linear-gradient(90deg, #ec407a, #d81b60);
        color: white;
        border-radius: 999px;
        border: none;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        font-size: 16px;
    }
    .stButton button:hover {
        background: linear-gradient(90deg, #f06292, #e91e63);
    }

    .result-box {
        background: #fff3f7;
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        border: 1px solid #f8bbd0;
        margin-top: 1.2rem;
    }

    .result-title {
        font-size: 20px;
        font-weight: 700;
        color: #ad1457;
        margin-bottom: 0.4rem;
    }

    .result-number {
        font-size: 34px;
        font-weight: 800;
        color: #d81b60;
    }

    .result-note {
        font-size: 14px;
        color: #555;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_features():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(BASE_DIR, "best_model.pkl")
    features_path = os.path.join(BASE_DIR, "feature_columns.pkl")

    model = joblib.load(model_path)
    feature_cols = joblib.load(features_path)

    return model, feature_cols


rf_model, feature_columns = load_model_and_features()

st.markdown(
    '<div class="main-title">🎓 Graduate Admission Prediction System</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="sub-title">Enter the student information below and the system will estimate the probability of admission</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown(
    '<h3 style="color:#c2185b; font-weight:700;">📋 Student Information</h3>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    gre = st.number_input("GRE Score", min_value=260, max_value=340, value=320, step=1)
    uni_rating = st.selectbox("University Rating (1 to 5)", options=[1, 2, 3, 4, 5], index=3)
    sop = st.number_input("Statement of Purpose Strength (1 to 5)", min_value=1.0, max_value=5.0, value=4.5, step=0.5)

with col2:
    toefl = st.number_input("TOEFL Score", min_value=0, max_value=120, value=110, step=1)
    lor = st.number_input("Letter of Recommendation Strength (1 to 5)", min_value=1.0, max_value=5.0, value=4.5, step=0.5)
    cgpa = st.number_input("CGPA (0 to 10)", min_value=0.0, max_value=10.0, value=8.5, step=0.1)

st.write("")
research_choice = st.radio("Does the student have research experience?", ["No", "Yes"], horizontal=True)
research = 1 if research_choice == "Yes" else 0
st.write("")

predict_btn = st.button("🔮 Predict Admission Probability", use_container_width=True)

if predict_btn:
    input_row = {
        "GRE Score": gre,
        "TOEFL Score": toefl,
        "University Rating": uni_rating,
        "SOP": sop,
        "LOR ": lor,   # keep the space to match training data
        "CGPA": cgpa,
        "Research": research
    }

    input_df = pd.DataFrame([[input_row[c] for c in feature_columns]], columns=feature_columns)

    pred = rf_model.predict(input_df)[0]
    prob = float(pred) * 100

    if prob >= 80:
        level = "Very High Chance of Admission 🎉"
        note = "The student has excellent chances, but the final decision depends on the university."
    elif prob >= 60:
        level = "Good Chance of Admission 👍"
        note = "Good chances, but improving GRE or CGPA could increase the probability."
    elif prob >= 40:
        level = "Moderate Chance of Admission ⚠️"
        note = "Several factors may need improvement to increase the admission chances."
    else:
        level = "Low Chance of Admission ❌"
        note = "It is recommended to improve scores or gain additional research experience."

    st.markdown(f"""
        <div class="result-box">
            <div class="result-title">Prediction Result</div>
            <div class="result-number">{prob:.1f}%</div>
            <div class="result-note">{level} — {note}</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
