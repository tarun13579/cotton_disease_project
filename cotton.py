import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

st.title("🌱 Cotton Plant Disease Prediction")
st.write("Upload plant details to detect disease using trained AI model.")

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset to reuse label encoding
df = pd.read_csv("cotton_plant_dataset.csv")
le_dict = {}

# Prepare encoders
for col in df.columns:
    le = LabelEncoder()
    le.fit(df[col])
    le_dict[col] = le

# UI Inputs
location = st.selectbox("Select Location", le_dict['Location/Field'].classes_)
leaf_color = st.selectbox("Leaf Color", le_dict['Leaf_Color'].classes_)
symptoms = st.selectbox("Symptoms", le_dict['Symptoms'].classes_)
previous_crop = st.selectbox("Previous Crop", le_dict['Previous_Crop'].classes_)
variety = st.selectbox("Cotton Variety", le_dict['Cotton_Variety'].classes_)

# Prediction Button
if st.button("Predict Disease"):
    user_data = pd.DataFrame({
        "Location/Field": [le_dict['Location/Field'].transform([location])[0]],
        "Leaf_Color": [le_dict['Leaf_Color'].transform([leaf_color])[0]],
        "Symptoms": [le_dict['Symptoms'].transform([symptoms])[0]],
        "Previous_Crop": [le_dict['Previous_Crop'].transform([previous_crop])[0]],
        "Cotton_Variety": [le_dict['Cotton_Variety'].transform([variety])[0]]
    })

    prediction = model.predict(user_data)[0]

    disease_name = le_dict['Disease_Type'].inverse_transform([prediction])[0]

    st.success(f"🌿 **Predicted Disease:** {disease_name}")
