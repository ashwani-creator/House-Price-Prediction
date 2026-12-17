import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Maison | House Price Intelligence",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# LUXURY REAL-ESTATE THEME
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    :root {
        --ink: #20221f;
        --muted: #77766f;
        --paper: #f5f3ee;
        --white: #fffefa;
        --gold: #b3945d;
        --gold-dark: #927447;
        --line: #e6e0d5;
        --green: #35483c;
    }

    .stApp {
        background: var(--paper);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(245, 243, 238, 0.92);
    }

    .block-container {
        max-width: 1380px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #20241f;
        border-right: 1px solid #343831;
    }

    [data-testid="stSidebar"] * {
        color: #f5f1e8;
    }

    .brand {
        font-family: 'Playfair Display', serif;
        color: #d1b783;
        font-size: 1.55rem;
        letter-spacing: 0.08em;
        padding: 0.5rem 0 0.2rem;
    }

    .side-caption {
        color: #c4c0b5;
        font-size: 0.78rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }

    .hero {
        position: relative;
        overflow: hidden;
        min-height: 330px;
        border-radius: 5px;
        padding: 3.2rem 3.4rem;
        margin: 0.3rem 0 2rem;
        display: flex;
        flex-direction: column;
        justify-content: center;
        background:
            linear-gradient(90deg, rgba(24, 29, 25, 0.91) 0%,
            rgba(24, 29, 25, 0.72) 52%, rgba(24, 29, 25, 0.20) 100%),
            url("https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=1800&q=85");
        background-size: cover;
        background-position: center 54%;
    }

    .hero-kicker {
        color: #d5bd91;
        text-transform: uppercase;
        letter-spacing: 0.22em;
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }

    .hero h1 {
        font-family: 'Playfair Display', serif;
        color: #fffdf7 !important;
        font-size: clamp(2.4rem, 5vw, 4.2rem);
        line-height: 1.08;
        font-weight: 500;
        max-width: 720px;
        margin: 0 0 1rem 0;
    }

    .hero p {
        color: #e9e4d9 !important;
        font-size: 1rem;
        line-height: 1.7;
        max-width: 600px;
        margin: 0;
    }

    .section-kicker {
        color: var(--gold-dark);
        text-transform: uppercase;
        letter-spacing: 0.18em;
        font-size: 0.70rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }

    .section-title {
        color: var(--ink);
        font-family: 'Playfair Display', serif;
        font-size: 1.9rem;
        margin: 0 0 0.35rem;
    }

    .section-copy {
        color: var(--muted);
        font-size: 0.93rem;
        margin-bottom: 1.2rem;
    }

    .stat-card {
        background: var(--white);
        border: 1px solid var(--line);
        padding: 1.05rem 1.2rem;
        min-height: 105px;
    }

    .stat-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.68rem;
        font-weight: 700;
    }

    .stat-value {
        color: var(--ink);
        font-family: 'Playfair Display', serif;
        font-size: 1.75rem;
        margin-top: 0.3rem;
    }

    .form-shell {
        background: var(--white);
        border: 1px solid var(--line);
        padding: 1.35rem 1.5rem 0.7rem;
    }

    .result-shell {
        background: #222720;
        color: #fffdf7;
        padding: 1.8rem 2rem;
        border-left: 4px solid var(--gold);
        margin: 1rem 0;
    }

    .result-label {
        color: #d4bd91;
        text-transform: uppercase;
        letter-spacing: 0.18em;
        font-size: 0.72rem;
        font-weight: 700;
    }

    .result-price {
        color: #fffdf7;
        font-family: 'Playfair Display', serif;
        font-size: clamp(2rem, 4vw, 3.25rem);
        margin: 0.45rem 0;
    }

    .result-note {
        color: #d2d0c8;
        font-size: 0.88rem;
        line-height: 1.6;
    }

    h2, h3 {
        font-family: 'Playfair Display', serif !important;
        color: var(--ink) !important;
    }

    label, [data-testid="stWidgetLabel"] p {
        color: #45463f !important;
        font-weight: 600 !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background: #fffefa;
        border-color: #dcd5c8;
        border-radius: 2px;
    }

    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background: #35483c;
        color: #fffdf7;
        border: 1px solid #35483c;
        border-radius: 2px;
        min-height: 3rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: #927447;
        border-color: #927447;
        color: white;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 1.2rem;
        border-bottom: 1px solid var(--line);
    }

    .stTabs [data-baseweb="tab"] {
        color: #68675f;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        color: #927447 !important;
    }

    div[data-testid="stMetric"] {
        background: var(--white);
        border: 1px solid var(--line);
        padding: 0.9rem 1rem;
        border-radius: 2px;
    }

    div[data-testid="stMetric"] label {
        color: var(--muted) !important;
    }

    div[data-testid="stMetricValue"] {
        color: var(--ink);
        font-family: 'Playfair Display', serif;
    }

    .footer {
        border-top: 1px solid var(--line);
        margin-top: 3rem;
        padding: 1.3rem 0 0.5rem;
        color: #858178;
        text-align: center;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
    }

    @media (max-width: 700px) {
        .hero {
            min-height: 290px;
            padding: 2rem 1.5rem;
        }
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .form-shell {
            padding: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# DATA + MODEL (ORIGINAL PREDICTION PIPELINE PRESERVED)
# ---------------------------------------------------------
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
    df = df.drop(columns=["street", "country"], errors="ignore")
    return df


@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop(columns=["price"])
    y = df["price"]

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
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


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">MAISON</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-caption">Property intelligence</div>',
        unsafe_allow_html=True
    )
    st.write("")
    st.markdown("---")
    st.markdown("**THE EXPERIENCE**")
    st.caption("A data-driven estimate of residential property value.")
    st.markdown("---")
    st.markdown("**TECHNOLOGY**")
    st.caption("Python · Streamlit · Scikit-learn")
    st.caption("Random Forest Regression")
    st.markdown("---")
    st.caption("Predictions are estimates based on patterns in the supplied dataset, not formal property valuations.")


# ---------------------------------------------------------
# HERO
# ---------------------------------------------------------
st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">Property intelligence · Est. with machine learning</div>
        <h1>Find the value<br>behind every address.</h1>
        <p>
            A refined house-price estimation experience, powered by
            machine learning and the patterns found in your property dataset.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# PROPERTY SHOWCASE
# ---------------------------------------------------------

image_col, text_col = st.columns([1.1, 1])

with image_col:
    st.image(
        "https://images.unsplash.com/photo-1600596542815-ffad4c1539a9"
        "?auto=format&fit=crop&w=1200&q=85",
        use_container_width=True
    )

with text_col:
    st.markdown(
        '<div class="section-kicker">Your next address</div>'
        '<div class="section-title">Every property has a story.</div>'
        '<div class="section-copy">'
        'Explore the property characteristics and discover '
        'a machine-learning-based price estimate.'
        '</div>',
        unsafe_allow_html=True
    )

st.write("")


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------
try:


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------
try:
    model, X, df = train_model()

    # Overview strip
    st.markdown('<div class="section-kicker">The platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">A clearer view of property value.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Explore your property details and receive an instant model-based estimate.</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Property records</div>'
            f'<div class="stat-value">{len(df):,}</div></div>',
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Input attributes</div>'
            f'<div class="stat-value">{len(X.columns)}</div></div>',
            unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            '<div class="stat-card"><div class="stat-label">Estimation engine</div>'
            '<div class="stat-value">Random Forest</div></div>',
            unsafe_allow_html=True
        )

    st.write("")
    tab_predict, tab_about = st.tabs(["Estimate a property", "About the model"])

    with tab_predict:
        st.markdown('<div class="section-kicker">Personalised estimate</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Tell us about the property.</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-copy">Enter the available property characteristics below. '
            'The form uses the features from your training dataset.</div>',
            unsafe_allow_html=True
        )

        user_input = {}

        with st.form("luxury_house_prediction_form"):
            # Dynamic form: every original model feature is retained.
            columns = st.columns(2)
            for i, feature in enumerate(X.columns):
                current_col = columns[i % 2]
                label = feature.replace("_", " ").title()

                with current_col:
                    if pd.api.types.is_numeric_dtype(X[feature]):
                        series = pd.to_numeric(X[feature], errors="coerce")
                        default_value = series.median()
                        min_value = series.min()
                        max_value = series.max()

                        if pd.isna(default_value) or pd.isna(min_value) or pd.isna(max_value):
                            st.warning(f"'{label}' has no usable numeric values in the dataset.")
                            user_input[feature] = st.number_input(
                                label,
                                value=0.0,
                                key=f"numeric_{feature}"
                            )
                        else:
                            min_value = float(min_value)
                            max_value = float(max_value)
                            default_value = float(default_value)

                            # Streamlit number_input requires max > min.
                            if min_value == max_value:
                                user_input[feature] = st.number_input(
                                    label,
                                    value=default_value,
                                    key=f"numeric_{feature}"
                                )
                            else:
                                user_input[feature] = st.number_input(
                                    label,
                                    min_value=min_value,
                                    max_value=max_value,
                                    value=min(max(default_value, min_value), max_value),
                                    key=f"numeric_{feature}"
                                )
                    else:
                        options = sorted(
                            X[feature].dropna().astype(str).unique().tolist()
                        )
                        if options:
                            user_input[feature] = st.selectbox(
                                label,
                                options,
                                key=f"category_{feature}"
                            )
                        else:
                            st.warning(f"No available options found for '{label}'.")
                            user_input[feature] = ""

            st.markdown("---")
            submitted = st.form_submit_button(
                "CALCULATE ESTIMATED VALUE",
                use_container_width=True
            )

        if submitted:
            try:
                input_df = pd.DataFrame([user_input], columns=X.columns)
                prediction = float(model.predict(input_df)[0])

                st.markdown(
                    f"""
                    <div class="result-shell">
                        <div class="result-label">Your estimated property value</div>
                        <div class="result-price">₹ {prediction:,.2f}</div>
                        <div class="result-note">
                            This estimate is generated by the Random Forest model
                            using patterns learned from the training dataset.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                result_col1, result_col2 = st.columns(2)
                result_col1.metric("Model", "Random Forest Regressor")
                result_col2.metric("Features submitted", len(user_input))

                st.download_button(
                    "Download estimate details",
                    data=pd.DataFrame([{
                        **user_input,
                        "estimated_price": prediction
                    }]).to_csv(index=False).encode("utf-8"),
                    file_name="house_price_estimate.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.caption(
                    "Important: This is a machine-learning estimate, not a certified "
                    "valuation or a guarantee of the actual market selling price."
                )
            except Exception as prediction_error:
                st.error(f"Could not generate the estimate: {prediction_error}")

    with tab_about:
        st.markdown('<div class="section-kicker">Behind the estimate</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">The model, explained.</div>', unsafe_allow_html=True)
        st.write(
            "This application uses a Random Forest Regressor to estimate house prices. "
            "The model is trained from the data.csv file when the application starts "
            "and uses the available property attributes as input features."
        )

        st.markdown("**How the pipeline works**")
        st.markdown(
            """
            1. **Data preparation** — removes rows without a target price and prepares date features when available.
            2. **Missing-value handling** — fills numeric values with the median and categorical values with the most frequent value.
            3. **Categorical encoding** — converts text categories into model-readable features using One-Hot Encoding.
            4. **Model training** — trains a Random Forest Regressor with 100 trees.
            5. **Price estimation** — predicts an estimated price from the property details entered above.
            """
        )

        st.info(
            "The current app does not calculate or display a test-set R², MAE, or RMSE. "
            "Those metrics should only be added after evaluating the model on held-out data."
        )

except Exception as e:
    st.error(f"Application error: {e}")
    st.info(
        "Check that data.csv is present in the same GitHub repository as app.py "
        "and that it contains a 'price' column."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

# FOOTER
st.markdown(
    """
    <div class="footer">
        MAISON · HOUSE PRICE INTELLIGENCE<br>
        Developed by <strong>Ashwani Kumari Singh</strong><br>
        Built with Python, Streamlit and Random Forest Regression
    </div>
    """,
    unsafe_allow_html=True,
)


