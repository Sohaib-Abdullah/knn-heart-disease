"""
Heart Disease Prediction — KNN (from scratch) Streamlit App
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from knn_model import KNNClassifier

DATA_PATH = Path(__file__).parent / "heart.csv"

FEATURE_INFO = {
    "age": ("Age (years)", "number", 29, 77, 54),
    "sex": ("Sex", "select", {0: "Female", 1: "Male"}, 1),
    "cp": (
        "Chest Pain Type",
        "select",
        {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-anginal Pain",
            3: "Asymptomatic",
        },
        0,
    ),
    "trestbps": ("Resting Blood Pressure (mm Hg)", "number", 94, 200, 132),
    "chol": ("Serum Cholesterol (mg/dl)", "number", 126, 564, 246),
    "fbs": ("Fasting Blood Sugar > 120 mg/dl", "select", {0: "No", 1: "Yes"}, 0),
    "restecg": (
        "Resting ECG",
        "select",
        {0: "Normal", 1: "ST-T Wave Abnormality", 2: "Left Ventricular Hypertrophy"},
        1,
    ),
    "thalach": ("Max Heart Rate Achieved", "number", 71, 202, 150),
    "exang": ("Exercise Induced Angina", "select", {0: "No", 1: "Yes"}, 0),
    "oldpeak": ("ST Depression (oldpeak)", "number", 0.0, 6.2, 1.0),
    "slope": (
        "Slope of Peak Exercise ST",
        "select",
        {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
        1,
    ),
    "ca": ("Number of Major Vessels (0–4)", "select", {i: str(i) for i in range(5)}, 0),
    "thal": (
        "Thalassemia",
        "select",
        {0: "Unknown", 1: "Fixed Defect", 2: "Normal", 3: "Reversible Defect"},
        2,
    ),
}

FEATURE_COLS = list(FEATURE_INFO.keys())


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    return df


@st.cache_resource
def train_model(k: int, test_size: float, random_state: int = 42):
    df = load_data()
    X = df[FEATURE_COLS].values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = KNNClassifier(k=k)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["No Disease", "Disease"], output_dict=True
    )

    return {
        "model": model,
        "scaler": scaler,
        "accuracy": acc,
        "cm": cm,
        "report": report,
        "y_test": y_test,
        "y_pred": y_pred,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def render_input_form():
    values = {}
    c1, c2 = st.columns(2)

    with c1:
        for key in FEATURE_COLS[:7]:
            label, kind, *rest = FEATURE_INFO[key]
            if kind == "number":
                lo, hi, default = rest
                step = 0.1 if key == "oldpeak" else 1
                values[key] = st.number_input(
                    label,
                    min_value=float(lo),
                    max_value=float(hi),
                    value=float(default),
                    step=float(step),
                )
            else:
                options, default = rest
                values[key] = st.selectbox(
                    label,
                    options=list(options.keys()),
                    format_func=lambda x, opts=options: opts[x],
                    index=list(options.keys()).index(default),
                )

    with c2:
        for key in FEATURE_COLS[7:]:
            label, kind, *rest = FEATURE_INFO[key]
            if kind == "number":
                lo, hi, default = rest
                step = 0.1 if key == "oldpeak" else 1
                values[key] = st.number_input(
                    label,
                    min_value=float(lo),
                    max_value=float(hi),
                    value=float(default),
                    step=float(step),
                )
            else:
                options, default = rest
                values[key] = st.selectbox(
                    label,
                    options=list(options.keys()),
                    format_func=lambda x, opts=options: opts[x],
                    index=list(options.keys()).index(default),
                )

    return values


def main():
    st.set_page_config(
        page_title="Heart Disease KNN",
        page_icon="❤️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .main-title { font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem; }
        .sub { color: #666; margin-bottom: 1.5rem; }
        .result-box {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            text-align: center;
            font-size: 1.35rem;
            font-weight: 600;
            margin-top: 1rem;
        }
        .disease { background: #ffe5e5; color: #b00020; border: 1px solid #f5c2c7; }
        .healthy { background: #e6f4ea; color: #137333; border: 1px solid #a8dab5; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="main-title">❤️ Heart Disease Prediction</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub">K-Nearest Neighbors (from scratch) on the UCI Heart Disease dataset</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Model Settings")
        k = st.slider("K (neighbors)", min_value=1, max_value=21, value=5, step=2)
        test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
        st.caption("Odd K values reduce ties in majority vote.")
        st.divider()
        st.markdown("**Dataset:** `heart.csv`")
        df = load_data()
        st.metric("Samples", len(df))
        st.metric("Features", len(FEATURE_COLS))

    result = train_model(k, test_size)

    tab_predict, tab_metrics, tab_data, tab_about = st.tabs(
        ["🔮 Predict", "📊 Model Metrics", "📁 Dataset", "ℹ️ About"]
    )

    with tab_predict:
        st.subheader("Enter patient details")
        inputs = render_input_form()

        if st.button("Predict", type="primary", width="stretch"):
            row = np.array([[inputs[c] for c in FEATURE_COLS]], dtype=float)
            row_s = result["scaler"].transform(row)
            pred = int(result["model"].predict(row_s)[0])
            vote = float(result["model"].predict_proba_vote(row_s)[0])

            if pred == 1:
                st.markdown(
                    f'<div class="result-box disease">⚠️ Heart Disease Likely<br>'
                    f'<span style="font-size:0.95rem;font-weight:500">'
                    f"Neighbor vote for disease: {vote*100:.0f}% ({k} neighbors)</span></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-box healthy">✅ Low Risk / No Disease<br>'
                    f'<span style="font-size:0.95rem;font-weight:500">'
                    f"Neighbor vote for disease: {vote*100:.0f}% ({k} neighbors)</span></div>",
                    unsafe_allow_html=True,
                )

            st.info(
                f"Model test accuracy with K={k}: **{result['accuracy']*100:.1f}%** "
                f"(train {result['n_train']} / test {result['n_test']})"
            )

    with tab_metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{result['accuracy']*100:.1f}%")
        m2.metric("K", k)
        m3.metric("Train size", result["n_train"])
        m4.metric("Test size", result["n_test"])

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Confusion Matrix")
            cm = result["cm"]
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: No Disease", "Actual: Disease"],
                columns=["Pred: No Disease", "Pred: Disease"],
            )
            st.dataframe(cm_df, width="stretch")
            st.caption(
                f"TN={cm[0,0]} | FP={cm[0,1]} | FN={cm[1,0]} | TP={cm[1,1]}"
            )

        with col_b:
            st.markdown("#### Classification Report")
            report_df = pd.DataFrame(result["report"]).T
            report_df = report_df.loc[
                ["No Disease", "Disease", "accuracy", "macro avg", "weighted avg"]
            ]
            st.dataframe(report_df.round(3), width="stretch")

        st.markdown("#### Accuracy vs K")
        ks = list(range(1, 22, 2))
        accs = [train_model(kk, test_size)["accuracy"] for kk in ks]
        acc_df = pd.DataFrame({"K": ks, "Accuracy": accs}).set_index("K")
        st.line_chart(acc_df)
        st.caption(f"Current K = {k} → accuracy {result['accuracy']*100:.1f}%")

    with tab_data:
        st.markdown("#### Preview")
        st.dataframe(df, width="stretch", height=320)

        st.markdown("#### Target distribution")
        counts = df["target"].value_counts().sort_index()
        dist_df = pd.DataFrame(
            {"Count": [counts.get(0, 0), counts.get(1, 0)]},
            index=["No Disease (0)", "Disease (1)"],
        )
        st.bar_chart(dist_df)

        st.markdown("#### Feature correlation with target")
        corr = (
            df.corr(numeric_only=True)["target"]
            .drop("target")
            .sort_values(key=abs, ascending=False)
        )
        corr_df = pd.DataFrame({"Correlation": corr})
        st.bar_chart(corr_df)

    with tab_about:
        st.markdown(
            """
            ### How it works
            This app uses a **K-Nearest Neighbors** classifier written from scratch
            (same logic as your notebook):

            1. Store all training samples (lazy learner)
            2. For a new patient, compute **Euclidean distance** to every training point
            3. Take the **K** closest neighbors
            4. Predict by **majority vote**

            Features are **standardized** (zero mean, unit variance) before distance
            calculation so large-scale features (e.g. cholesterol) don't dominate.

            ### Features
            | Column | Meaning |
            |--------|---------|
            | age | Age in years |
            | sex | 0 = female, 1 = male |
            | cp | Chest pain type (0–3) |
            | trestbps | Resting blood pressure |
            | chol | Serum cholesterol |
            | fbs | Fasting blood sugar > 120 |
            | restecg | Resting ECG results |
            | thalach | Maximum heart rate |
            | exang | Exercise-induced angina |
            | oldpeak | ST depression |
            | slope | Slope of peak exercise ST |
            | ca | Number of major vessels (0–4) |
            | thal | Thalassemia |
            | target | 1 = disease, 0 = no disease |
            """
        )


if __name__ == "__main__":
    main()
