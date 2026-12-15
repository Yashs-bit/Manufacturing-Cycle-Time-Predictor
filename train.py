import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("data/manufacturing_data.csv")

# 2. Separate features and target
X = df.drop("cycle_time", axis=1)
y = df["cycle_time"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 4. Initialize Linear Regression
model = LinearRegression()

# 5. Train the model
model.fit(X_train, y_train)

# 6. Generate predictions
y_pred = model.predict(X_test)

# 7. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- MODEL EVALUATION ---")

print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 8. Train baseline model
baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

print(f"\nBaseline MAE: {baseline_mae:.4f}")

# 9. Display learned coefficients
print("\n--- LEARNED COEFFICIENTS ---")

for feature, coefficient in zip(
    X.columns, model.coef_
):
    print(f"{feature}: {coefficient:.4f}")

print(f"Intercept: {model.intercept_:.4f}")

# 10. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/linear_regression.pkl"
)

# 11. Generate evaluation graph
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.7)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "--"
)

plt.xlabel("Actual Cycle Time (seconds)")
plt.ylabel("Predicted Cycle Time (seconds)")
plt.title("Actual vs Predicted Cycle Time")

plt.tight_layout()
plt.savefig("prediction_results.png")
plt.close()

# 12. Test model with new machine parameters
sample = pd.DataFrame([{
    "temperature": 50,
    "machine_speed": 1400,
    "tool_wear": 20,
    "complexity": 2
}])

prediction = model.predict(sample)[0]

print("\n--- SAMPLE PREDICTION ---")

print(f"Predicted Cycle Time: {prediction:.2f} seconds")

print("\nModel trained and saved successfully!")