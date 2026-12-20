import pandas as pd
import numpy as np
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

df = pd.read_csv(
    "data/heart.csv",
    names=columns,
    na_values="?"
)

print("\nDATASET LOADED SUCCESSFULLY")
print("Dataset shape:", df.shape)


# ==========================================
# STEP 2: SEPARATE INPUT AND TARGET
# ==========================================

X = df.drop("num", axis=1)
y = (df["num"] > 0).astype(int)

print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET DISTRIBUTION:")
print(y.value_counts().sort_index())


# ==========================================
# STEP 3: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING SPLIT COMPLETED")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())


# ==========================================
# STEP 4: DATA PREPROCESSING
# ==========================================

numeric_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


print("\nPREPROCESSING PIPELINE CREATED")


# ==========================================
# STEP 5: CREATE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}


# ==========================================
# STEP 6: TRAIN AND EVALUATE MODELS
# ==========================================

results = {}
trained_models = {}
confusion_matrices = {}

for name, classifier in models.items():

    model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Store results
    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    trained_models[name] = model

    # Calculate confusion matrix
    cm = confusion_matrix(y_test, predictions)

    # Store each model's confusion matrix
    confusion_matrices[name] = cm.tolist()

    # Display model results
    print("\n--------------------------------")
    print("MODEL:", name)
    print("--------------------------------")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))


# ==========================================
# STEP 7: SAVE ALL CONFUSION MATRICES
# ==========================================

with open("confusion_matrices.json", "w") as file:
    json.dump(confusion_matrices, file, indent=4)

print("\nAll confusion matrices saved successfully!")


# ==========================================
# STEP 8: COMPARE MACHINE LEARNING MODELS
# ==========================================

results_df = pd.DataFrame(results).T

print("\nMODEL COMPARISON")
print(results_df)

# Save comparison results
results_df.to_csv(
    "model_comparison.csv",
    index_label="Model"
)

print("\nModel comparison results saved successfully!")


# ==========================================
# STEP 9: SELECT AND SAVE BEST MODEL
# ==========================================

best_model_name = results_df["F1 Score"].idxmax()

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "best_heart_model.pkl"
)

print("\nBEST MODEL:", best_model_name)

print("Model saved successfully as best_heart_model.pkl")


# ==========================================
# STEP 10: PROJECT COMPLETION
# ==========================================

print("\n================================")
print("MACHINE LEARNING PHASE COMPLETED")
print("================================")

print("\nGenerated Files:")
print("1. confusion_matrices.json")
print("2. model_comparison.csv")
print("3. best_heart_model.pkl")