import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")
st.write("Predict house prices using Machine Learning.")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")
    df.columns = df.columns.str.strip()

    if "price" not in df.columns:
        raise ValueError("Dataset must contain a price column.")

    df = df.dropna(subset=["price"]).copy()

    # Extract date features
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        df["year"] = dates.dt.year
        df["month"] = dates.dt.month
        df = df.drop(columns=["date"])

    # Remove high-cardinality or unnecessary columns
    df = df.drop(
        columns=["street", "country"],
        errors="ignore"
    )

    return df

@st.cache_resource
def train_model():
    df = load_data()

    X = df.drop(columns=["price"])
    y = df["price"]

    numeric_cols = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X, y)

    return model, X, df

try:
    model, X, df = train_model()

    st.success("Machine Learning model trained successfully!")

    st.subheader("Enter House Details")

    user_input = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(X.columns):
        current_col = col1 if i % 2 == 0 else col2

        with current_col:
            if pd.api.types.is_numeric_dtype(X[feature]):
                default_value = float(X[feature].median())
                min_value = float(X[feature].min())
                max_value = float(X[feature].max())

                user_input[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value
                )

            else:
                options = sorted(
                    X[feature].dropna().astype(str).unique().tolist()
                )

                user_input[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options
                )

    if st.button("Predict House Price", type="primary"):
        input_df = pd.DataFrame([user_input])

        prediction = model.predict(input_df)[0]

        st.subheader("Estimated House Price")

        st.success(
            f"₹ {prediction:,.2f}"
        )

        st.info(
            "This is an estimated price based on the "
            "patterns learned from the training dataset."
        )

    st.divider()
    st.caption("Developed using Python, Streamlit and Random Forest Regression.")

except Exception as e:
    st.error(f"Application error: {e}")
