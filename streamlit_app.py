import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("model/house_price_model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("House Price Prediction System")
st.write("Enter house features to predict the price.")

overall_qual = st.number_input("Overall Quality", min_value=1, max_value=10, value=5)
gr_liv_area = st.number_input("Ground Living Area (sq ft)", min_value=100)
total_bsmt = st.number_input("Total Basement Area", min_value=0)
garage_cars = st.number_input("Garage Cars", min_value=0, max_value=5)
full_bath = st.number_input("Full Bathrooms", min_value=0, max_value=5)
year_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)

if st.button("Predict Price"):
    features = np.array([[ 
        overall_qual,
        gr_liv_area,
        total_bsmt,
        garage_cars,
        full_bath,
        year_built
    ]])

    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")
