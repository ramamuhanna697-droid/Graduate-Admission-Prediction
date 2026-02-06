# Graduate Admission Prediction System

A web-based application built using **Streamlit** to predict the **probability of a student being admitted to a graduate program** based on academic and profile-related features.

The system uses a **Machine Learning model (Random Forest Regressor)** trained on historical admission data and provides an intuitive user interface for real-time predictions.

---

## Features
- Clean and user-friendly web interface
- Predicts admission probability as a percentage (%)
- Uses a trained Machine Learning model saved as `.pkl`
- Provides descriptive feedback based on prediction level
- Supports deployment as a public web link

---

## Machine Learning Model
- **Algorithm:** Random Forest Regressor  
- **Target Variable:** Chance of Admit  
- **Input Features:**
  - GRE Score
  - TOEFL Score
  - University Rating
  - Statement of Purpose (SOP)
  - Letter of Recommendation (LOR)
  - CGPA
  - Research Experience

The model outputs a value between 0 and 1, which is converted into a percentage in the application.

---

## Project Structure
ML_PROJECT/
│
├── Adm_web_app/
│   ├── app.py
│   ├── best_model.pkl
│   └── feature_columns.pkl
│
├── AI model/
│   └── Graduate_Admission_Prediction_ml_project
│
├── Data/
│   └── adm_data.csv
│
├── presentation/
│   └── Graduate_Admission_Presentation.pdf
│
├── requirements.txt
└── README.md

## Auther 
Rama muhana
