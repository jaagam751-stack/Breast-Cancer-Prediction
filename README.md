# 🧬 Cancer Prediction System

A Machine Learning-based web application that predicts whether a tumor is **Benign** or **Malignant** using medical input features.


---

## 🚀 Live Demo

👉 **Deployed App:**  
https://breast-cancer-prediction-dashboard.streamlit.app/

---

## 📌 Project Overview

This project uses Machine Learning to classify tumors based on diagnostic features.  
It helps in early detection by predicting:

- 🟢 Benign (Non-cancerous)  
- 🔴 Malignant (Cancerous)  

Such systems are widely used in healthcare as decision-support tools to assist doctors. :contentReference[oaicite:0]{index=0}  

---

## 🚀 Features

- 🔍 Manual Input Prediction (Sliders)
- 📂 Dataset Upload (Bulk Prediction)
- 📊 Probability Output (Benign % / Malignant %)
- 🎨 Attractive UI (3D styling)
- ⚡ Fast and Real-time Results

---

## 🧠 Technologies Used

- Python  
- Streamlit  
- NumPy  
- Pandas  
- Scikit-learn  

---

## 📁 Project Structure
Breast-Cancer-Prediction/
│
├── cancer.py.ipynb # Model training notebook
├── app.py # Streamlit web app
├── model.pkl # Trained ML model
├── data.csv # Dataset (optional)
└── README.md


---

## ⚙️ Installation

1. Clone the repository:
git clone https://github.com/jaagam751-stack/Breast-Cancer-Prediction.git
cd Breast-Cancer-Prediction

2. Install dependencies:
pip install -r requirements.txt

3. Run the app:
streamlit run app.py


---

## 📂 Dataset Information

The model is trained using the **Breast Cancer Wisconsin Dataset**, which includes:

- Radius  
- Texture  
- Perimeter  
- Area  
- Smoothness  
- Other cell features  

Target variable:
- `B` → Benign  
- `M` → Malignant  

---

## 📊 How It Works

1. User inputs tumor parameters OR uploads dataset  
2. Data is preprocessed (cleaning, formatting)  
3. Model predicts classification  
4. Output shows:
   - Prediction (Benign / Malignant)
   - Confidence percentage  

---
