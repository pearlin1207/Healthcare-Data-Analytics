import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folder for saving graphs
os.makedirs("eda_results", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/heart_cleaned.csv")

print("EDA started successfully!")

# Display first five records
print("\nFirst five records:")
print(df.head())

# Display dataset information
print("\nDataset information:")
df.info()

# Statistical summary
print("\nStatistical summary:")
print(df.describe())

# Target value distribution
print("\nTarget value counts:")
print(df["num"].value_counts().sort_index())


# =====================================
# 1. AGE DISTRIBUTION GRAPH
# =====================================

plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="age", bins=15, kde=True)

plt.title("Age Distribution of Records")
plt.xlabel("Age")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("eda_results/age_distribution.png")
plt.show()
plt.close()


# =====================================
# 2. CHOLESTEROL DISTRIBUTION GRAPH
# =====================================

plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="chol", bins=20, kde=True)

plt.title("Cholesterol Distribution")
plt.xlabel("Cholesterol Level")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("eda_results/cholesterol_distribution.png")
plt.show()
plt.close()


# =====================================
# 3. TARGET CATEGORY DISTRIBUTION
# =====================================

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="num")

plt.title("Target Category Distribution")
plt.xlabel("Target Category")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("eda_results/target_distribution.png")
plt.show()
plt.close()


# =====================================
# 4. CORRELATION HEATMAP
# =====================================

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("eda_results/correlation_heatmap.png")
plt.show()
plt.close()


# =====================================
# 5. AGE VS MAXIMUM HEART RATE
# =====================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="age",
    y="thalach",
    hue="num",
    palette="viridis"
)

plt.title("Age vs Maximum Heart Rate")
plt.xlabel("Age")
plt.ylabel("Maximum Heart Rate")
plt.legend(title="Target Category")

plt.tight_layout()
plt.savefig("eda_results/age_vs_heart_rate.png")
plt.show()
plt.close()


# =====================================
# COMPLETION MESSAGE
# =====================================

print("\nAll five EDA graphs saved successfully!")
print("Check the eda_results folder.")