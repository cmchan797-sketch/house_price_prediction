import streamlit as st
from predict import predict_house_price
st.set_page_config(page_title="House Price Predictor", page_icon="n")
st.title("House Price Prediction")
st.write("Enter house details to estimate an approximate price.")
area = st.number_input("Area (sq. ft.)", min_value=100.0, value=1200.0, step=50.0)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=2)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=20, value=2)
age = st.number_input("House age (years)", min_value=0, max_value=200, value=5)
location = st.text_input("Location", value="CityA")
if st.button("Predict House Price"):
    if not location.strip():
        st.error("Please enter a location.")
    else:
        try:
            price = predict_house_price(
                area, bedrooms, bathrooms, age, location.strip()
            )
            st.success(f"Estimated price: {price:,.2f}")
            st.caption("This is a model estimate, not a formal property valuation.")
        except FileNotFoundError:
            st.error("Trained model not found. Run: python train_model.py")
        except Exception as error:
            st.error(f"Prediction failed: {error}")