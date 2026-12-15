import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Manufacturing Cycle Time Predictor",
    page_icon="⚙️",
    layout="wide"
)

# Load trained ML model
@st.cache_resource
def load_model():
    return joblib.load(
        "models/linear_regression.pkl"
    )

model = load_model()

# Application title
st.title("⚙️ Manufacturing Cycle Time Predictor")

st.caption(
    "Industrial Machine Learning | Linear Regression"
)

st.write(
    "Predict manufacturing cycle time based on "
    "machine operating parameters."
)

st.divider()

# Sidebar input parameters
st.sidebar.header("Machine Parameters")

temperature = st.sidebar.slider(
    "Machine Temperature (°C)",
    min_value=30,
    max_value=80,
    value=50
)

speed = st.sidebar.slider(
    "Machine Speed (RPM)",
    min_value=800,
    max_value=2000,
    value=1400
)

wear = st.sidebar.slider(
    "Tool Wear (%)",
    min_value=0,
    max_value=100,
    value=20
)

complexity = st.sidebar.selectbox(
    "Component Complexity",
    options=[1, 2, 3],
    index=1
)

# Display selected parameters
st.subheader("Machine Operating Parameters")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Temperature",
    f"{temperature} °C"
)

col2.metric(
    "Machine Speed",
    f"{speed} RPM"
)

col3.metric(
    "Tool Wear",
    f"{wear}%"
)

col4.metric(
    "Complexity",
    complexity
)

# Prediction
st.subheader("Cycle Time Prediction")

if st.sidebar.button(
    "Predict Cycle Time",
    type="primary"
):

    input_data = pd.DataFrame([{
        "temperature": temperature,
        "machine_speed": speed,
        "tool_wear": wear,
        "complexity": complexity
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed successfully!")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Cycle Time",
        f"{prediction:.2f} seconds"
    )

    if prediction > 0:

        production_rate = 3600 / prediction

        col2.metric(
            "Estimated Ideal Production Rate",
            f"{production_rate:.1f} units/hour"
        )

else:
    st.info(
        "Select machine parameters and click "
        "Predict Cycle Time."
    )

st.divider()

# Analysis tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Model Evaluation",
    "Data Analysis",
    "ML Concepts",
    "Dataset"
])

# Model evaluation
with tab1:

    st.subheader("Actual vs Predicted Cycle Time")

    st.image(
        "prediction_results.png"
    )

    st.subheader("Learned Model Coefficients")

    coefficients = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Coefficient": model.coef_
    })

    st.dataframe(coefficients)

    st.metric(
        "Model Intercept",
        f"{model.intercept_:.4f}"
    )

# EDA visualization
with tab2:

    st.subheader("Exploratory Data Analysis")

    st.image(
        "results/feature_analysis.png"
    )

# ML concepts
with tab3:

    st.subheader("Linear Regression")

    st.write(
        "Linear Regression is a supervised machine "
        "learning algorithm used to predict "
        "continuous numerical values."
    )

    st.latex(
        r"\hat{y}=b+w_1x_1+w_2x_2+w_3x_3+w_4x_4"
    )

    st.subheader("Loss Function — Mean Squared Error")

    st.latex(
        r"MSE=\frac{1}{n}\sum_{i=1}^{n}"
        r"(y_i-\hat{y}_i)^2"
    )

    st.markdown("""
    - **Learning type:** Supervised Learning
    - **Problem type:** Regression
    - **Optimization:** Ordinary Least Squares
    - **Activation function:** Not required
    - **Evaluation:** MAE, MSE, RMSE and R²
    - **Training data:** 80%
    - **Testing data:** 20%
    """)

# Dataset preview
with tab4:

    st.subheader("Manufacturing Dataset")

    df = pd.read_csv(
        "data/manufacturing_data.csv"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Records",
        df.shape[0]
    )

    col2.metric(
        "Input Features",
        df.shape[1] - 1
    )

    st.dataframe(df)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

# Footer
st.divider()

st.warning(
    "This application uses synthetic manufacturing data "
    "and is intended for educational purposes only."
)

st.caption(
    "Developed by Yash S. Waje | "
    "Daily ML Challenge | Day 01 | Project 01"
)