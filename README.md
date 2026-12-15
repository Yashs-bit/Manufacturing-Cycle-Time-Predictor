# Manufacturing Cycle Time Predictor

![Python](https://img.shields.io/badge/Python-ML-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-red)

## Project Overview

An industrial machine learning proof of concept
that predicts manufacturing cycle time using
Multiple Linear Regression.

The application also estimates ideal hourly
production capacity based on predicted cycle time.

## Application Preview

![Application Screenshot](screenshot.png)

## Business Problem

Manufacturing cycle time may vary depending on
machine operating conditions and component complexity.

Using fixed cycle-time assumptions can lead to:

- Inaccurate production planning
- Incorrect capacity estimation
- Unexpected production delays
- Inefficient resource allocation

## Proposed Solution

A machine learning application that estimates
cycle time using four machine operating parameters.

The predicted cycle time is also used to calculate
estimated ideal hourly production capacity.

## Input Features

| Feature | Description | Range |
|---------|-------------|-------|
| Temperature | Machine operating temperature | 30–80 °C |
| Machine Speed | Rotational speed | 800–2000 RPM |
| Tool Wear | Assumed tool deterioration | 0–100% |
| Complexity | Manufacturing difficulty | 1–3 |

### Component Complexity

- Level 1: Simple component
- Level 2: Moderately complex component
- Level 3: Highly complex component

Complexity is represented using ordinal encoding.

## Output

- Predicted cycle time in seconds
- Estimated ideal production rate in units/hour

The production rate is calculated as:

Production Rate = 3600 / Predicted Cycle Time

This assumes one component per cycle and no downtime.

## Machine Learning Algorithm

### Multiple Linear Regression

Linear Regression is a supervised machine learning
algorithm used to predict continuous numerical values.

Multiple Linear Regression uses more than one
input feature to predict a target variable.

### Mathematical Equation

$$
\hat{y}=b+w_1x_1+w_2x_2+w_3x_3+w_4x_4
$$

Where:

- x: Input feature
- w: Learned coefficient
- b: Intercept
- y-hat: Predicted cycle time

### Loss Function

Mean Squared Error (MSE):

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

The model minimizes the sum of squared residuals,
which is equivalent to minimizing MSE for a
fixed training dataset.

### Optimization Method

Ordinary Least Squares (OLS).

### Activation Function

No activation function is required for standard
Linear Regression.

### Learning Type

Supervised Learning.

### Problem Type

Regression.

## Dataset

- Dataset type: Synthetic manufacturing data
- Total observations: 500
- Input features: 4
- Target variable: Cycle time
- Training samples: 400
- Testing samples: 100
- Train-test split: 80:20
- Random seed: 42

## Exploratory Data Analysis

The following data analysis techniques were used:

- Missing-value analysis
- Duplicate-record analysis
- Statistical summary
- Correlation analysis
- Feature relationship visualization

![Feature Analysis](results/feature_analysis.png)

## Project Architecture

```mermaid
flowchart TD
    A[Synthetic Dataset Generation] --> B[Exploratory Data Analysis]
    B --> C[Feature and Target Separation]
    C --> D[Train-Test Split]
    D --> E[Linear Regression Training]
    E --> F[Model Evaluation]
    E --> G[Model Serialization]
    G --> H[Streamlit Dashboard]
    H --> I[Machine Input Parameters]
    I --> J[Cycle Time Prediction]
    J --> K[Ideal Production Rate]
```

## Learned Model Parameters

| Parameter | Learned Value |
|-----------|--------------:|
| Temperature | 0.2557 |
| Machine Speed | -0.0119 |
| Tool Wear | 0.1438 |
| Complexity | 5.1800 |
| Intercept | 29.6073 |

## Model Evaluation

| Metric | Result |
|--------|--------|
| MAE | Update from terminal |
| MSE | Update from terminal |
| RMSE | Update from terminal |
| R² Score | Update from terminal |
| Baseline MAE | Update from terminal |

### Baseline Comparison

A DummyRegressor using the mean strategy
was implemented as a baseline model.

The Linear Regression model is evaluated against
this baseline to measure predictive improvement.

## Actual vs Predicted Results

![Prediction Results](prediction_results.png)

## Application Features

- Interactive machine parameter selection
- Real-time cycle time prediction
- Estimated ideal production capacity
- Learned coefficient visualization
- Model evaluation graph
- Exploratory data analysis dashboard
- Dataset preview
- Machine learning concept explanation

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project Structure

```text
manufacturing-cycle-time-predictor/
├── data/
│   └── manufacturing_data.csv
├── models/
│   └── linear_regression.pkl
├── results/
│   └── feature_analysis.png
├── generate_data.py
├── eda.py
├── train.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── prediction_results.png
└── screenshot.png
```

## Installation and Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate dataset:

```bash
python generate_data.py
```

Perform exploratory data analysis:

```bash
python eda.py
```

Train and evaluate the model:

```bash
python train.py
```

Launch the application:

```bash
python -m streamlit run app.py
```

## Machine Learning Concepts Covered

- Supervised Learning
- Multiple Linear Regression
- Features and Target Variables
- Synthetic Data Generation
- Exploratory Data Analysis
- Correlation
- Ordinal Encoding
- Train-Test Splitting
- Ordinary Least Squares
- Mean Squared Error
- Model Evaluation Metrics
- Baseline Comparison
- Coefficients and Intercept
- Model Serialization
- Model Inference
- ML Application Development

## Limitations

This project uses synthetic manufacturing data
generated from a predefined linear relationship.

The model has not been validated using actual
industrial production data.

Production capacity estimates do not consider
downtime, maintenance, rejected components,
changeover time or material availability.

This application is an educational proof of
concept and is not intended for actual machine
control or operational decisions.

## Future Improvements

- Integration with real manufacturing datasets
- Comparison with nonlinear ML algorithms
- Cross-validation
- Residual analysis
- Prediction uncertainty estimation
- Integration with industrial monitoring systems

## Author

Yash S. Waje

Daily Machine Learning Project Challenge

Day 01 | Project 01 | Linear Regression