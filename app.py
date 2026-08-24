import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import time

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Models
from sklearn.linear_model import (
    LogisticRegression, LinearRegression,
    SGDClassifier, SGDRegressor
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)

st.set_page_config(page_title="LearnML", layout="wide")
st.title("🚀 LearnML - Interactive ML Pipeline")

# ---------------- SESSION STATE INIT ----------------
for key in [
    "df", "df_clean", "df_encoded", "X", "y",
    "problem_type", "model", "trained",
    "X_test", "y_test", "suggested_model"
]:
    if key not in st.session_state:
        st.session_state[key] = None

# ---------------- DATA ----------------
dataset_option = st.selectbox(
    "Select Dataset",
    ["None", "Iris", "Titanic", "Wine", "Diamonds"]
)

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if dataset_option != "None" or uploaded_file:
    if dataset_option == "Iris":
        df = sns.load_dataset("iris")
    elif dataset_option == "Titanic":
        df = sns.load_dataset("titanic")
    elif dataset_option == "Diamonds":
        df = sns.load_dataset("diamonds")
    elif dataset_option == "Wine":
        from sklearn.datasets import load_wine
        data = load_wine()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df["target"] = data.target
    elif uploaded_file:
        df = pd.read_csv(uploaded_file)

    st.session_state["df"] = df

# ---------------- DISPLAY ----------------
if st.session_state["df"] is not None:
    df = st.session_state["df"]

    st.subheader("Dataset")
    st.dataframe(df)
    st.write("Shape:", df.shape)
    st.dataframe(df.isnull().sum())

    # -------- HANDLE NULL --------
    if st.button("Handle Missing Values"):
        df_clean = df.copy()

        num_cols = df_clean.select_dtypes(include=np.number).columns
        cat_cols = df_clean.select_dtypes(exclude=np.number).columns

        for col in num_cols:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)

        for col in cat_cols:
            df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

        st.session_state["df_clean"] = df_clean

    if st.session_state["df_clean"] is not None:
        st.success("Missing handled")
        st.dataframe(st.session_state["df_clean"])

    # -------- ENCODE --------
    if st.button("Encode Dataset") and st.session_state["df_clean"] is not None:
        df_encoded = pd.get_dummies(st.session_state["df_clean"], drop_first=True)
        st.session_state["df_encoded"] = df_encoded

    if st.session_state["df_encoded"] is not None:
        st.success("Encoded")
        st.dataframe(st.session_state["df_encoded"])

        # -------- TARGET --------
        target = st.selectbox("Select Target", st.session_state["df_encoded"].columns)

        X = st.session_state["df_encoded"].drop(target, axis=1)
        y = st.session_state["df_encoded"][target]

        st.session_state["X"] = X
        st.session_state["y"] = y

        # -------- PROBLEM TYPE --------
        if y.nunique() <= 10:
            problem_type = "classification"
        else:
            problem_type = "regression"

        st.session_state["problem_type"] = problem_type
        st.info(f"Problem Type: {problem_type}")

        # -------- SCALING --------
        scaler_option = st.selectbox(
            "Scaler",
            ["None", "StandardScaler", "MinMaxScaler"]
        )

        if st.button("Apply Scaling"):
            X_scaled = X.copy()

            if scaler_option == "StandardScaler":
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_scaled)

            elif scaler_option == "MinMaxScaler":
                scaler = MinMaxScaler()
                X_scaled = scaler.fit_transform(X_scaled)

            X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

            st.session_state["X"] = X_scaled
            st.success("Scaled")

    # -------- MODEL SUGGESTION --------
    if st.session_state["X"] is not None:

        X = st.session_state["X"]
        y = st.session_state["y"]
        problem_type = st.session_state["problem_type"]

        if st.button("Suggest Best Model"):
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Random Forest": RandomForestClassifier(),
                "KNN": KNeighborsClassifier()
            }

            best_model = None
            best_score = -np.inf

            for name, model in models.items():
                try:
                    score = np.mean(cross_val_score(model, X, y, cv=3))
                    if score > best_score:
                        best_score = score
                        best_model = name
                except:
                    pass

            st.session_state["suggested_model"] = best_model
            st.success(f"Suggested: {best_model}")

        # -------- MODEL UI --------
        model_list = [
            "Logistic Regression", "Random Forest",
            "Decision Tree", "KNN", "SVM",
            "SGD Classifier"
        ]

        if problem_type == "regression":
            model_list = [
                "Linear Regression", "Random Forest",
                "Decision Tree", "KNN", "SVR",
                "SGD Regressor"
            ]

        if st.session_state["suggested_model"]:
            st.info(f"Recommended: {st.session_state['suggested_model']}")

        model_option = st.selectbox("Model", model_list)

        # -------- PARAMETERS --------
        params = {}

        if model_option == "Random Forest":
            params["n_estimators"] = st.slider("n_estimators", 10, 200, 100)

        elif model_option == "KNN":
            params["n_neighbors"] = st.slider("n_neighbors", 1, 15, 5)

        elif "SGD" in model_option:
            params["epochs"] = st.slider("Epochs", 1, 30, 10)

        # -------- TRAIN --------
        if st.button("Train Model"):

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # ---- MODEL BUILD ----
            if model_option == "Logistic Regression":
                model = LogisticRegression(max_iter=1000)

            elif model_option == "Random Forest":
                if problem_type == "classification":
                    model = RandomForestClassifier(n_estimators=params.get("n_estimators", 100))
                else:
                    model = RandomForestRegressor(n_estimators=params.get("n_estimators", 100))

            elif model_option == "Decision Tree":
                model = DecisionTreeClassifier() if problem_type == "classification" else DecisionTreeRegressor()

            elif model_option == "KNN":
                model = KNeighborsClassifier(n_neighbors=params.get("n_neighbors", 5)) \
                    if problem_type == "classification" else KNeighborsRegressor()

            elif model_option == "SVM":
                model = SVC() if problem_type == "classification" else SVR()

            # ---- SGD WITH EPOCHS ----
            elif model_option == "SGD Classifier":
                model = SGDClassifier()
                progress = st.progress(0)

                classes = np.unique(y_train)
                for epoch in range(params["epochs"]):
                    model.partial_fit(X_train, y_train, classes=classes)
                    progress.progress((epoch+1)/params["epochs"])

            elif model_option == "SGD Regressor":
                model = SGDRegressor()
                progress = st.progress(0)

                for epoch in range(params["epochs"]):
                    model.partial_fit(X_train, y_train)
                    progress.progress((epoch+1)/params["epochs"])

            else:
                model.fit(X_train, y_train)

            if "SGD" not in model_option:
                with st.spinner("Training..."):
                    time.sleep(1)
                    model.fit(X_train, y_train)

            st.session_state["model"] = model
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test
            st.session_state["trained"] = True

            st.success("Model trained!")

    # -------- PREDICT --------
    if st.session_state["trained"]:

        if st.button("Predict"):

            model = st.session_state["model"]
            X_test = st.session_state["X_test"]
            y_test = st.session_state["y_test"]

            y_pred = model.predict(X_test)

            st.dataframe(pd.DataFrame(y_pred, columns=["Prediction"]))

            problem_type = st.session_state["problem_type"]

            if problem_type == "classification":
                acc = accuracy_score(y_test, y_pred)
                st.write("Accuracy:", acc)
                score = acc
            else:
                r2 = r2_score(y_test, y_pred)
                st.write("R2:", r2)
                score = r2

            # feedback
            if score > 0.85:
                st.success("🔥 Excellent model!")
            elif score > 0.65:
                st.info("👍 Good but improvable")
            else:
                st.warning("⚠️ Poor performance")

            csv = pd.DataFrame(y_pred).to_csv(index=False)

            st.download_button("Download Predictions", csv, "pred.csv")

    st.success("🎉 Pipeline complete!")