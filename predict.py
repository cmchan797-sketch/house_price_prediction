import joblib
import pandas as pd
MODEL_PATH = "models/house_price_model.pkl"
def load_model():
    return joblib.load(MODEL_PATH)
def predict_house_price(area, bedrooms, bathrooms, age, location):
    model = load_model()
    house = pd.DataFrame([{
        "area": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age": age, "location": location
    }])
    return float(model.predict(house)[0])
if __name__ == "__main__":
    price = predict_house_price(1500, 3, 2, 5, "CityA")
    print(f"Estimated house price: {price:,.2f}")