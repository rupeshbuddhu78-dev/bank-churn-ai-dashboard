import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Page Configuration
st.set_page_config(page_title="Bank AI Platform", page_icon="🏦", layout="wide")
st.title("🏦 AI-Powered Banking Customer Retention Platform")
st.markdown("Predict customer churn risk in real-time using Machine Learning.")

# 2. Load the exported files from Kaggle
@st.cache_resource # Isse model baar-baar load nahi hoga, app fast chalega
def load_models():
    model = joblib.load('xgboost_churn_model.pkl')
    scaler = joblib.load('data_scaler.pkl')
    model_columns = joblib.load('model_columns.pkl')
    return model, scaler, model_columns

model, scaler, model_columns = load_models()

# 3. Create Frontend UI (Input Form)
st.subheader("👤 Enter Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
    age = st.number_input("Age", min_value=18, max_value=100, value=40)
    tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)
    
with col2:
    balance = st.number_input("Balance ($)", min_value=0.0, value=60000.0)
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
    estimated_salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=50000.0)

with col3:
    geography = st.selectbox("Country", ["France", "Spain", "Germany"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
    has_crcard = st.selectbox("Has Credit Card?", ["Yes", "No"])

# 4. Prediction Logic (Jab button press hoga)
if st.button("🚀 Predict Churn Risk", type="primary"):
    
    # User ke inputs ko dictionary me daalo
    input_data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': 1 if has_crcard == "Yes" else 0,
        'IsActiveMember': 1 if is_active == "Yes" else 0,
        'EstimatedSalary': estimated_salary
    }
    
    # DataFrame banao
    df = pd.DataFrame([input_data])
    
    # --- Feature Engineering ---
    df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['TenureAgeRatio'] = df['Tenure'] / df['Age']
    df['CreditScoreAgeRatio'] = df['CreditScore'] / df['Age']
    df['ProductsPerTenure'] = df['NumOfProducts'] / (df['Tenure'] + 1)
    
    # --- Encoding ---
    df_encoded = pd.get_dummies(df, columns=['Geography', 'Gender'])
    
    # --- Match Columns with Trained Model ---
    for col in model_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[model_columns] # Exact order me lagana
    
    # --- Scaling ---
    scaled_data = scaler.transform(df_encoded)
    
    # --- Prediction ---
    prob = model.predict_proba(scaled_data)[0][1]
    
    # 5. Display Result Beautifully
    st.markdown("---")
    if prob > 0.5:
        st.error(f"⚠️ **HIGH RISK ALERT:** There is a {prob*100:.1f}% probability that this customer will churn.")
        st.warning("💡 **Action Recommended:** Assign to Relationship Manager & send a retention offer immediately.")
    else:
        st.success(f"✅ **SAFE:** The customer is likely to stay. Churn probability is only {prob*100:.1f}%.")