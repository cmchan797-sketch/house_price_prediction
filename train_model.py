import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
DATA_PATH = "dataset/housing.csv"
MODEL_PATH = "models/house_price_model.pkl"
TARGET = "price"
def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = {"area", "bedrooms", "bathrooms", "age", "location", TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.drop_duplicates()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    X = df[["area", "bedrooms", "bathrooms", "age", "location"]]
    y = df[TARGET]
    numeric = ["area", "bedrooms", "bathrooms", "age"]
    categorical = ["location"]
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", num_pipe, numeric),
        ("categorical", cat_pipe, categorical)
    ])
    models = {      "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42)
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    best_name, best_pipeline = None, None
    best_mae = float("inf")
    for name, estimator in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        print(f"\\n{name}")
        print(f"MAE: {mae:,.2f}")
        print(f"R2: {r2:.3f}")
        if mae < best_mae:
            best_mae, best_name, best_pipeline = mae, name, pipeline
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\\nSelected model: {best_name}")
    print(f"Saved model to: {MODEL_PATH}")
if __name__ == "__main__":
    main()