# 🩺 Diabetes Risk Prediction System

## Overview

A machine learning-based web application that predicts the likelihood of diabetes using patient health metrics such as Glucose, BMI, Blood Pressure, Insulin, Age, and other medical attributes.

The model is trained on the Pima Indians Diabetes Dataset using Logistic Regression and achieves an accuracy of **74.67%**.

## Features

* Real-time diabetes risk prediction
* Probability score estimation
* Interactive Streamlit dashboard
* User-friendly interface
* Feature importance analysis

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Joblib

## Dataset

Pima Indians Diabetes Dataset

Features:

* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age

Target:

* Outcome (0 = No Diabetes, 1 = Diabetes)

## Machine Learning Workflow

1. Data Loading and Exploration
2. Data Preprocessing
3. Train-Test Split
4. Logistic Regression Model Training
5. Model Evaluation
6. Model Serialization using Joblib
7. Deployment with Streamlit

## Model Performance

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 74.67%   |
| Random Forest       | 72.08%   |

Selected Model: Logistic Regression

## Installation

```bash
git clone <repository-url>
cd Diabetes-Risk-Prediction-System

pip install -r requirements.txt
```

## Run Locally

```bash
streamlit run app.py
```

## Project Structure

```text
Diabetes-Risk-Prediction-System
│
├── app.py
├── train.py
├── diabetes_model.pkl
├── requirements.txt
├── README.md
└── screenshots
```

## Future Improvements

* Advanced ML models (XGBoost, LightGBM)
* Explainable AI (SHAP)
* Deployment on Render
* Medical recommendation system

## Author

Kanishka
