import os
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Number of data samples
n = 500

# Generate input features
temperature = np.random.uniform(30, 80, n)
machine_speed = np.random.uniform(800, 2000, n)
tool_wear = np.random.uniform(0, 100, n)
complexity = np.random.randint(1, 4, n)

# Add random noise
noise = np.random.normal(0, 2, n)

# Generate target variable
cycle_time = (
    30
    + 0.25 * temperature
    - 0.012 * machine_speed
    + 0.15 * tool_wear
    + 5 * complexity
    + noise
)

# Create Pandas DataFrame
df = pd.DataFrame({
    "temperature": temperature,
    "machine_speed": machine_speed,
    "tool_wear": tool_wear,
    "complexity": complexity,
    "cycle_time": cycle_time
})

# Create data folder
os.makedirs("data", exist_ok=True)

# Save dataset as CSV
df.round(2).to_csv(
    "data/manufacturing_data.csv",
    index=False
)

# Display dataset information
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset generated successfully!")
print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())