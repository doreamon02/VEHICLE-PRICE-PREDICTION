import streamlit as st
import pandas as pd
import joblib

model = joblib.load(r"D:\unified\Vehicle Price Prediction\vehicle_price_model.pkl")
st.set_page_config(page_title="Vehicle Price Predictor 🚗", page_icon="🚗", layout="centered")

st.title("🚘 Vehicle Price Prediction System")
st.write("Enter the details of a vehicle below to estimate its price.")

# Create input fields
make = st.text_input("Make (e.g., Toyota, Ford, BMW)")
model_name = st.text_input("Model (e.g., Camry, F-150, X5)")
year = st.number_input("Year", min_value=1990, max_value=2025, step=1)
engine = st.text_input("Engine details (e.g., 2.0L, Electric, V6)")
cylinders = st.number_input("Cylinders", min_value=2, max_value=16, step=1)
fuel = st.selectbox("Fuel Type", ["Gasoline", "Diesel", "Electric", "Hybrid", "Other"])
mileage = st.number_input("Mileage (in miles)", min_value=0, step=100)
transmission = st.selectbox("Transmission", ["Automatic", "Manual", "Other"])
trim = st.text_input("Trim (optional)")
body = st.text_input("Body Type (e.g., SUV, Sedan, Truck)")
doors = st.number_input("Doors", min_value=2, max_value=6, step=1)
exterior_color = st.text_input("Exterior Color")
interior_color = st.text_input("Interior Color")
drivetrain = st.selectbox("Drivetrain", ["All-Wheel Drive", "Front-Wheel Drive", "Rear-Wheel Drive", "Other"])

# Prepare input data as DataFrame
input_data = pd.DataFrame({
    "make": [make],
    "model": [model_name],
    "year": [year],
    "engine": [engine],
    "cylinders": [cylinders],
    "fuel": [fuel],
    "mileage": [mileage],
    "transmission": [transmission],
    "trim": [trim],
    "body": [body],
    "doors": [doors],
    "exterior_color": [exterior_color],
    "interior_color": [interior_color],
    "drivetrain": [drivetrain]
})

# Predict button
if st.button("🔍 Predict Vehicle Price"):
    predicted_price = model.predict(input_data)[0]
    st.success(f"💰 Estimated Price: **${predicted_price:,.2f}**")
