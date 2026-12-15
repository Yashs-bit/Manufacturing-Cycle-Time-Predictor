import os
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/manufacturing_data.csv")

# Basic dataset information
print("Dataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

# Correlation analysis
print("\nCorrelation Matrix:")
print(df.corr())

# Create results folder
os.makedirs("results", exist_ok=True)

# Input features
features = [
    "temperature",
    "machine_speed",
    "tool_wear",
    "complexity"
]

# Visualize relationships
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for feature, ax in zip(features, axes.flatten()):

    ax.scatter(
        df[feature],
        df["cycle_time"],
        alpha=0.6
    )

    ax.set_xlabel(feature)
    ax.set_ylabel("Cycle Time (seconds)")
    ax.set_title(f"{feature} vs Cycle Time")

plt.tight_layout()
plt.savefig("results/feature_analysis.png")
plt.close()

print("\nEDA completed successfully!")