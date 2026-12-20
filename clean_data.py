import pandas as pd
import numpy as np

# Column names of the Heart Disease dataset
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Load dataset
df = pd.read_csv(
    "data/heart.csv",
    names=columns,
    na_values="?"
)

print("Dataset loaded successfully!")

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nDataset dimensions:")
print(df.shape)
print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())
print("\nDuplicate records:")
print(df.duplicated().sum())
cleaned_df = df.copy()

numerical_columns = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_columns = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# Fill missing numerical values with median
for column in numerical_columns:
    cleaned_df[column] = cleaned_df[column].fillna(
        cleaned_df[column].median()
    )

# Fill missing categorical values with mode
for column in categorical_columns:
    cleaned_df[column] = cleaned_df[column].fillna(
        cleaned_df[column].mode()[0]
    )

print("\nMissing values after cleaning:")
print(cleaned_df.isnull().sum())

print("\nTotal missing values after cleaning:")
print(cleaned_df.isnull().sum().sum())
cleaned_df.to_csv("data/heart_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Final dimensions:", cleaned_df.shape)