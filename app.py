import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# UI
st.title("🛒 Sales Lead Success Prediction App")
st.markdown("Enter visit details to predict if a store will place an order.")

# Input widgets
visit_duration = st.slider("Visit Duration (minutes)", 1, 60, 15)
store_type = st.selectbox("Store Type", ["Grocery", "Pharmacy", "General"])
previous_orders = st.slider("Previous Orders", 0, 10, 2)
distance = st.slider("Distance from Warehouse (km)", 0.5, 20.0, 5.0)
promotion_shown = st.radio("Promotion Shown?", ["Yes", "No"])

# Encode inputs
store_encoder = LabelEncoder()
store_encoder.fit(["Grocery", "Pharmacy", "General"])
store_encoded = store_encoder.transform([store_type])[0]

promo_encoder = LabelEncoder()
promo_encoder.fit(["No", "Yes"])
promo_encoded = promo_encoder.transform([promotion_shown])[0]

# Prepare input DataFrame
input_df = pd.DataFrame([[visit_duration, store_encoded, previous_orders, distance, promo_encoded]],
                        columns=["visit_duration", "store_type", "previous_orders", "distance_from_warehouse", "promotion_shown"])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    result = "✅ Likely to Place Order" if prediction == 1 else "❌ Unlikely to Order"
    st.subheader("Prediction Result:")
    st.success(result)
