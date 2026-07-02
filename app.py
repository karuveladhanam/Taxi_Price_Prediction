import streamlit as st
import pickle
import numpy as np

# Load Model
with open("lasso_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load Scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Taxi Trip Price Prediction", page_icon="🚖")

st.title("🚖 Taxi Trip Price Prediction")
st.write("Predict the Taxi Trip Price using Lasso Regression")

st.markdown("---")

# ------------------------
# User Inputs
# ------------------------

trip_distance = st.number_input("Trip Distance (km)", min_value=0.0)

time = st.selectbox(
    "Time of Day",
    ["Afternoon", "Evening", "Morning", "Night"]
)

day = st.selectbox(
    "Day of Week",
    ["Weekday", "Weekend"]
)

passenger = st.number_input(
    "Passenger Count",
    min_value=1,
    max_value=6,
    value=1
)

traffic = st.selectbox(
    "Traffic Conditions",
    ["High", "Low", "Medium"]
)

weather = st.selectbox(
    "Weather",
    ["Clear", "Rain", "Snow"]
)

base_fare = st.number_input("Base Fare")

per_km_rate = st.number_input("Per Km Rate")

per_min_rate = st.number_input("Per Minute Rate")

duration = st.number_input("Trip Duration (Minutes)")

# ------------------------
# Encoding
# ------------------------

time_map = {
    "Afternoon":0,
    "Evening":1,
    "Morning":2,
    "Night":3
}

day_map = {
    "Weekday":0,
    "Weekend":1
}

traffic_map = {
    "High":0,
    "Low":1,
    "Medium":2
}

weather_map = {
    "Clear":0,
    "Rain":1,
    "Snow":2
}

# ------------------------
# Prediction
# ------------------------

if st.button("Predict Price"):

    sample = np.array([[
        trip_distance,
        time_map[time],
        day_map[day],
        passenger,
        traffic_map[traffic],
        weather_map[weather],
        base_fare,
        per_km_rate,
        per_min_rate,
        duration
    ]])

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)

    st.success(f"Estimated Taxi Trip Price: ₹ {prediction[0]:.2f}")
