import streamlit as st
import pandas as pd 
import pickle
import numpy as np

st.title(" Multiple Disease Prediction App")

# ---------------- Load Models ----------------
# Load kidney model and scaler
with open('kidney_model.pkl', 'rb') as f:
    kidney_model = pickle.load(f)

with open('kidney_scaler.pkl', 'rb') as f:
    kidney_scaler = pickle.load(f)

with open("stacking_model.pkl", "rb") as f:
    liver_model = pickle.load(f)
with open("liver_scaler.pkl", "rb") as f:
    liver_scaler = pickle.load(f)

with open("rf_parkinson_model.pkl", "rb") as f:
    parkinsons_model = pickle.load(f)  
with open("scaler.pkl", "rb") as f:
    parkinsons_scaler = pickle.load(f)

# ---------------- Sidebar ----------------
st.sidebar.header("Select Disease")

if "disease" not in st.session_state:
    st.session_state.disease = None

if st.sidebar.button(" Kidney Disease"):
    st.session_state.disease = "kidney"

if st.sidebar.button(" Liver Disease"):
    st.session_state.disease = "liver"

if st.sidebar.button(" Parkinson's Disease"):
    st.session_state.disease = "parkinsons"

disease = st.session_state.disease









# ---------------- Kidney Section ----------------
if disease == "kidney":    
   st.header("Enter Patient Details")

# Numeric features
age = st.number_input("Age", min_value=0, max_value=120, value=25)
bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=80)
sg = st.number_input("Specific Gravity (SG)", min_value=1.0, max_value=1.030, value=1.020, step=0.001)
al = st.number_input("Albumin (AL)", min_value=0, max_value=5, value=0)
su = st.number_input("Sugar (SU)", min_value=0, max_value=5, value=0)
bgr = st.number_input("Blood Glucose Random (BGR)", min_value=0, max_value=500, value=90)
bu = st.number_input("Blood Urea (BU)", min_value=0, max_value=200, value=10)
sc = st.number_input("Serum Creatinine (SC)", min_value=0.0, max_value=20.0, value=1.0, step=0.01)
sod = st.number_input("Sodium (SOD)", min_value=0, max_value=200, value=135)
pot = st.number_input("Potassium (POT)", min_value=0, max_value=10, value=4)
hemo = st.number_input("Hemoglobin (HEMO)", min_value=0.0, max_value=20.0, value=15.0, step=0.1)
pcv = st.number_input("PCV", min_value=0, max_value=100, value=45)
wc = st.number_input("WBC", min_value=0, max_value=20000, value=8000)
rc = st.number_input("RBC", min_value=0.0, max_value=10.0, value=5.0, step=0.1)

# Categorical / binary features
rbc = st.selectbox("RBC Abnormal?", options=[0,1], index=1)
pc = st.selectbox("Pus Cell?", options=[0,1], index=1)
pcc = st.selectbox("Pus Cell Clumps?", options=[0,1], index=0)
ba = st.selectbox("Bacteria?", options=[0,1], index=0)
htn = st.selectbox("Hypertension?", options=[0,1], index=0)
dm = st.selectbox("Diabetes Mellitus?", options=[0,1], index=0)
cad = st.selectbox("Coronary Artery Disease?", options=[0,1], index=0)
appet = st.selectbox("Appetite?", options=[0,1], index=1)
pe = st.selectbox("Pedal Edema?", options=[0,1], index=0)
ane = st.selectbox("Anemia?", options=[0,1], index=0)

# ---------------- Prediction ----------------
if st.button("Predict Kidney Disease"):
    # Collect features in the exact order used in training
    user_input = np.array([[age, bp, sg, al, su, bgr, bu, sc, sod, pot,
                            hemo, pcv, wc, rc, rbc, pc, pcc, ba, htn, dm,
                            cad, appet, pe, ane]])
    
    # Scale input
    user_input_scaled = kidney_scaler.transform(user_input)
    
    # Predict
    pred = kidney_model.predict(user_input_scaled)[0]
    proba = kidney_model.predict_proba(user_input_scaled)[0][1]  # probability of disease
    
    # Risk level
    if proba < 0.3:
        risk = "Low"
    elif proba < 0.7:
        risk = "Medium"
    else:
        risk = "High"
    
    # Display results
    st.subheader("Prediction Results")
    st.write("Prediction:", "Kidney Disease" if pred == 1 else "No Kidney Disease")
    st.write("Probability of Disease:", round(proba, 2))
    st.write("Risk Level:", risk)




# ---------------- Liver Section ----------------
# ---------------- Liver Section ----------------
# ---------------- Liver Section ----------------
elif disease == "liver":
    st.subheader(" Liver Disease Prediction")
    

    # ---------------- Inputs ----------------
    age = st.number_input("Age", min_value=1, max_value=120, value=40)
    gender = st.selectbox("Gender", ["Male", "Female"])
    total_bilirubin = st.number_input("Total Bilirubin", min_value=0.0, value=1.2, step=0.1)
    direct_bilirubin = st.number_input("Direct Bilirubin", min_value=0.0, value=0.5, step=0.1)
    alkaline_phosphotase = st.number_input("Alkaline Phosphotase", min_value=0, value=200)
    alt = st.number_input("Alamine Aminotransferase (ALT)", min_value=0, value=30)
    ast = st.number_input("Aspartate Aminotransferase (AST)", min_value=0, value=35)
    total_proteins = st.number_input("Total Proteins", min_value=0.0, value=6.5, step=0.1)
    albumin = st.number_input("Albumin", min_value=0.0, value=3.5, step=0.1)
    agr = st.number_input("Albumin/Globulin Ratio", min_value=0.0, value=1.0, step=0.1)

    # ---------------- Feature Engineering ----------------
    gender_encoded = 1 if gender == "Male" else 0
    bilirubin_ratio = direct_bilirubin / (total_bilirubin + 1e-5)
    liver_enzyme_score = alt + ast
    protein_balance = total_proteins - albumin
    agr_flag = 1 if agr < 1 else 0

    log_total_bilirubin = np.log1p(total_bilirubin)
    log_direct_bilirubin = np.log1p(direct_bilirubin)
    log_alkaline_phosphotase = np.log1p(alkaline_phosphotase)
    log_alt = np.log1p(alt)
    log_ast = np.log1p(ast)

    enzyme_bilirubin = liver_enzyme_score * bilirubin_ratio
    protein_enzyme = protein_balance * liver_enzyme_score

    # ---------------- Prepare Input DataFrame ----------------
    input_df = pd.DataFrame([[
        age, total_bilirubin, direct_bilirubin, alkaline_phosphotase,
        alt, ast, total_proteins, albumin, agr,
        bilirubin_ratio, liver_enzyme_score, protein_balance,
        agr_flag, gender_encoded,
        log_total_bilirubin, log_direct_bilirubin, log_alkaline_phosphotase,
        log_alt, log_ast, enzyme_bilirubin, protein_enzyme
    ]], columns=[
        "Age", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
        "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens",
        "Albumin", "Albumin_and_Globulin_Ratio", "Bilirubin_Ratio",
        "LiverEnzymeScore", "ProteinBalance", "AGR_Flag", "Gender_encoded",
        "Log_Total_Bilirubin", "Log_Direct_Bilirubin", "Log_Alkaline_Phosphotase",
        "Log_Alamine_Aminotransferase", "Log_Aspartate_Aminotransferase",
        "Enzyme_Bilirubin", "Protein_Enzyme"
    ])

    st.write(" Input Data Preview:")
    st.dataframe(input_df)

    # ---------------- Prediction ----------------
    if st.button(" Predict Liver Disease"):
        # Ensure columns are in correct order
        input_df = input_df[[
            "Age", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
            "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens",
            "Albumin", "Albumin_and_Globulin_Ratio", "Bilirubin_Ratio",
            "LiverEnzymeScore", "ProteinBalance", "AGR_Flag", "Gender_encoded",
            "Log_Total_Bilirubin", "Log_Direct_Bilirubin", "Log_Alkaline_Phosphotase",
            "Log_Alamine_Aminotransferase", "Log_Aspartate_Aminotransferase",
            "Enzyme_Bilirubin", "Protein_Enzyme"
        ]]

        # Scale input
        X_scaled = liver_scaler.transform(input_df)

        # Predict
        prediction = liver_model.predict(X_scaled)[0]
        probability = liver_model.predict_proba(X_scaled)[0][1]

        # Determine risk level
        if probability >= 0.75:
            risk = " High Risk"
        elif probability >= 0.5:
            risk = " Moderate Risk"
        else:
            risk = " Low Risk"

        result = "Liver Disease Detected" if prediction == 1 else "No Liver Disease"

        # Display results
        st.subheader("Prediction Results")
        st.success(f"**Prediction:** {result}")
        st.write(f"**Probability of Disease:** {probability:.2f}")
        st.write(f"**Risk Level:** {risk}")

        # ---------------- Clinical Hint ----------------
        if risk == " Low Risk":
            st.info("All key liver parameters appear within healthy ranges.")
        elif risk == " Moderate Risk":
            st.warning("Some liver enzymes or proteins are slightly off — consider retesting.")
        else:
            st.error("Multiple abnormal markers detected — please consult a specialist.")







# ---------------- Parkinson's ----------------
# ---------------- Parkinson's Section ----------------
# ---------------- Parkinson's ----------------
elif disease == "parkinsons":
    st.subheader("🧠 Parkinson's Disease Prediction")
    st.info("Enter patient voice measurements:")

    # ---------------- Inputs ----------------
    input_data = {}
    input_data['MDVP:Fo(Hz)'] = st.number_input("MDVP:Fo(Hz)", value=119.992)
    input_data['MDVP:Fhi(Hz)'] = st.number_input("MDVP:Fhi(Hz)", value=157.302)
    input_data['MDVP:Flo(Hz)'] = st.number_input("MDVP:Flo(Hz)", value=74.997)
    input_data['MDVP:Jitter(%)'] = st.number_input("MDVP:Jitter(%)", value=0.00784)
    input_data['MDVP:Jitter(Abs)'] = st.number_input("MDVP:Jitter(Abs)", value=0.00007)
    input_data['MDVP:RAP'] = st.number_input("MDVP:RAP", value=0.0037)
    input_data['MDVP:PPQ'] = st.number_input("MDVP:PPQ", value=0.005)
    input_data['Jitter:DDP'] = st.number_input("Jitter:DDP", value=0.011)

    input_data['MDVP:Shimmer'] = st.number_input("MDVP:Shimmer", value=0.043)
    input_data['MDVP:Shimmer(dB)'] = st.number_input("MDVP:Shimmer(dB)", value=0.426)
    input_data['Shimmer:APQ3'] = st.number_input("Shimmer:APQ3", value=0.02)
    input_data['Shimmer:APQ5'] = st.number_input("Shimmer:APQ5", value=0.03)
    input_data['MDVP:APQ'] = st.number_input("MDVP:APQ", value=0.028)
    input_data['Shimmer:DDA'] = st.number_input("Shimmer:DDA", value=0.081)

    input_data['NHR'] = st.number_input("NHR", value=0.022)
    input_data['HNR'] = st.number_input("HNR", value=21.0)
    input_data['RPDE'] = st.number_input("RPDE", value=0.45)
    input_data['DFA'] = st.number_input("DFA", value=0.65)
    input_data['spread1'] = st.number_input("spread1", value=-4.0)
    input_data['spread2'] = st.number_input("spread2", value=-1.0)
    input_data['D2'] = st.number_input("D2", value=2.1)
    input_data['PPE'] = st.number_input("PPE", value=0.3)

    # ---------------- Prediction ----------------
    if st.button("🔍 Predict Parkinson's Disease"):
        input_df = pd.DataFrame([input_data])

        # Keep only original training columns in exact order
        model_features = [
            'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
            'MDVP:Jitter(%)','MDVP:Jitter(Abs)','MDVP:RAP','MDVP:PPQ','Jitter:DDP',
            'MDVP:Shimmer','MDVP:Shimmer(dB)','Shimmer:APQ3','Shimmer:APQ5','MDVP:APQ','Shimmer:DDA',
            'NHR','HNR','RPDE','DFA','spread1','spread2','D2','PPE'
        ]
        input_df = input_df[model_features]

        # Scale input
        X_scaled = parkinsons_scaler.transform(input_df)

        # Predict
        prediction = parkinsons_model.predict(X_scaled)[0]
        probability = parkinsons_model.predict_proba(X_scaled)[0][1]

        # Display results
        result = "Parkinson's Disease Detected" if prediction == 1 else "No Parkinson's Disease"
        st.subheader("Prediction Results")
        st.success(f"**Prediction:** {result}")
        st.write(f"**Probability:** {probability:.2f}")

        # Risk level
        if probability >= 0.75:
            risk = "🔴 High Risk"
        elif probability >= 0.5:
            risk = "🟠 Moderate Risk"
        else:
            risk = "🟢 Low Risk"

        st.write(f"**Risk Level:** {risk}")
