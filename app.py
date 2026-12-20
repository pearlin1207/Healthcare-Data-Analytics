import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Healthcare Data Analytics",
    page_icon="🏥",
    layout="wide"
)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("data/heart.csv", header=None, na_values="?")

@st.cache_resource
def load_model():
    return joblib.load("best_heart_model.pkl")


columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

df = load_data()
df.columns = columns

model = load_model()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Healthcare Analytics")
st.sidebar.write("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Home",
        "Dataset Overview",
        "Data Analysis",
        "Model Performance",
        "Prediction Demo"
    ]
)


# ==========================================
# PAGE 1: HOME
# ==========================================

if page == "Home":

    st.title("Healthcare Data Analytics")
    st.subheader("Patient Dataset Classification System")

    st.write("""
    Welcome to the Healthcare Data Analytics dashboard.

    This project uses Python, Data Analysis and Machine Learning
    to explore a heart disease dataset and demonstrate
    educational dataset classification.
    """)

    st.image(
        "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d",
        caption="Healthcare Data Analytics",
        use_container_width=True
    )

    st.markdown("### Project Objectives")

    st.write("""
    - Analyze healthcare dataset records.
    - Perform data cleaning and preprocessing.
    - Explore relationships between dataset features.
    - Train and compare machine learning algorithms.
    - Demonstrate educational predictions.
    """)

    st.info(
        "This project is for educational purposes only. "
        "It is not a medical diagnosis or a validated patient risk assessment."
    )


# ==========================================
# PAGE 2: DATASET OVERVIEW
# ==========================================

elif page == "Dataset Overview":

    st.title("Dataset Overview")

    st.write("Explore the heart disease dataset used in this project.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", len(df))

    with col2:
        st.metric("Total Features", len(df.columns) - 1)

    with col3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    st.write("Number of Rows:", df.shape[0])
    st.write("Number of Columns:", df.shape[1])

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().rename("Missing Values")
    )


# ==========================================
# PAGE 3: DATA ANALYSIS
# ==========================================

elif page == "Data Analysis":

    st.title("Exploratory Data Analysis")
    st.write("Visual exploration of the healthcare dataset.")

    # Create two columns
    col1, col2 = st.columns(2)

    # CHART 1: AGE DISTRIBUTION
    with col1:
        st.subheader("1. Age Distribution")

        fig, ax = plt.subplots(figsize=(4,2))
        sns.histplot(df["age"].dropna(), kde=True, ax=ax)
        ax.set_xlabel("Age")
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # CHART 2: CHOLESTEROL DISTRIBUTION
    with col2:
        st.subheader("2. Cholesterol Distribution")

        fig, ax = plt.subplots(figsize=(4,2))
        sns.histplot(df["chol"].dropna(), kde=True, ax=ax)
        ax.set_xlabel("Cholesterol")
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # CHART 3: TARGET CATEGORY DISTRIBUTION
    with col1:
        st.subheader("3. Target Category Distribution")

        target = (df["num"] > 0).astype(int)

        fig, ax = plt.subplots(figsize=(4,2))
        sns.countplot(x=target, ax=ax)
        ax.set_xlabel("Dataset Class")
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # CHART 4: CORRELATION HEATMAP
    with col2:
        st.subheader("4. Correlation Heatmap")

        numeric_df = df.apply(pd.to_numeric, errors="coerce")

        fig, ax = plt.subplots(figsize=(5,2.5))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            annot_kws={"size": 5},
            ax=ax
        )
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # CHART 5: AGE VS MAXIMUM HEART RATE
    with col1:
        st.subheader("5. Age vs Maximum Heart Rate")

        fig, ax = plt.subplots(figsize=(4,2))
        sns.scatterplot(
            data=df,
            x="age",
            y="thalach",
            hue="num",
            ax=ax
        )
        ax.set_xlabel("Age")
        ax.set_ylabel("Maximum Heart Rate")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ==========================================
# PAGE 4: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.write(
        "Comparison of Logistic Regression, Decision Tree "
        "and Random Forest models."
    )

    # Load model comparison results
    results_df = pd.read_csv("model_comparison.csv")

    st.subheader("Model Comparison Table")

    st.dataframe(results_df, use_container_width=True)

    st.success("Model performance results loaded successfully!")

    # Performance graphs
    st.subheader("Model Performance Comparison Graphs")

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    for metric in metrics:

        st.write(f"### {metric} Comparison")

        st.bar_chart(
            results_df.set_index("Model")[[metric]]
        )

    # Load all confusion matrices
    with open("confusion_matrices.json", "r") as file:
        confusion_matrices = json.load(file)

    st.subheader("Confusion Matrices")

    for model_name, matrix in confusion_matrices.items():

        st.write(f"### {model_name}")

        cm_df = pd.DataFrame(
            matrix,
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"]
        )

        st.dataframe(cm_df, use_container_width=True)


# ==========================================
# PAGE 5: PREDICTION DEMO
# ==========================================

elif page == "Prediction Demo":

    st.title("Educational Prediction Demo")

    st.write("""
    Enter sample feature values to demonstrate how the
    trained machine learning model classifies a dataset record.
    """)

    st.info(
        "This prediction is not a medical diagnosis or a "
        "real-world patient risk assessment."
    )

    st.subheader("Enter Feature Values")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50
        )

        sex = st.selectbox(
            "Sex",
            [0, 1]
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [1, 2, 3, 4]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=50,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=50,
            max_value=700,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar",
            [0, 1]
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate",
            min_value=50,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "Oldpeak",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "Slope",
            [1, 2, 3]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thal",
            [3, 6, 7]
        )

    if st.button("Run Educational Prediction"):

        input_data = pd.DataFrame(
            [[
                age, sex, cp, trestbps, chol,
                fbs, restecg, thalach, exang,
                oldpeak, slope, ca, thal
            ]],
            columns=[
                "age", "sex", "cp", "trestbps", "chol",
                "fbs", "restecg", "thalach", "exang",
                "oldpeak", "slope", "ca", "thal"
            ]
        )

        prediction = model.predict(input_data)

        st.subheader("Prediction Result")

        st.write(
            "Predicted dataset class:",
            int(prediction[0])
        )

        st.info(
            "Class 0 and Class 1 are dataset labels only. "
            "They should not be interpreted as a medical assessment."
        )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.markdown("---")
st.sidebar.caption("Healthcare Data Analytics Project")
st.sidebar.caption("Educational Student Project")