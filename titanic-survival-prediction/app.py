"""
Titanic Survival Prediction - Streamlit Web Application
-------------------------------------------------------
Interactive Machine Learning web dashboard built with Streamlit, Scikit-learn,
Pandas, NumPy, Joblib, and Plotly.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"
DATA_PATH = BASE_DIR / "data" / "titanic.csv"

FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "Fare", "SibSp", "Parch", "Embarked"]

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean white & navy-blue theme styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0B1F3A;
        }
        [data-testid="stSidebar"] {
            background-color: #0B1F3A;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] * {
            color: #F8FAFC;
        }
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 12px;
        }
        .metric-label {
            font-size: 13px;
            color: #475569;
            margin-bottom: 4px;
        }
        .metric-value {
            font-size: 28px;
            font-weight: 700;
            color: #0B1F3A;
        }
        .stButton > button[kind="primary"] {
            background-color: #0B1F3A;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            padding: 0.55rem 1.25rem;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #163561;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_model():
    """Load the saved Scikit-learn pipeline from disk and cache it."""
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


@st.cache_data
def load_evaluation_metrics():
    """Load real model evaluation metrics generated during training."""
    if not METRICS_PATH.exists():
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def validate_passenger_inputs(
    pclass: int,
    sex: str,
    age: float,
    fare: float,
    sibsp: int,
    parch: int,
    embarked: str,
) -> tuple[bool, str]:
    """Validate user inputs before sending them to the prediction pipeline."""
    if pclass not in (1, 2, 3):
        return False, "Passenger Class must be 1st, 2nd, or 3rd."
    if sex not in ("female", "male"):
        return False, "Gender must be Female or Male."
    if age < 1 or age > 80:
        return False, "Age must be between 1 and 80 years."
    if fare < 0 or np.isnan(fare):
        return False, "Ticket Fare cannot be negative or missing."
    if sibsp < 0 or parch < 0:
        return False, "Family member counts cannot be negative."
    if embarked not in ("S", "C", "Q"):
        return False, "Embarkation Port must be Southampton, Cherbourg, or Queenstown."
    return True, ""


def initialize_session_state():
    """Initialize Streamlit navigation and prediction state."""
    if "page" not in st.session_state:
        st.session_state.page = "Home Dashboard"
    if "prediction_result" not in st.session_state:
        st.session_state.prediction_result = None
    if "passenger_input" not in st.session_state:
        st.session_state.passenger_input = None


def render_home_page(metrics_data: dict | None):
    """Page 1: Home Dashboard."""
    st.title("Titanic Survival Prediction")
    st.subheader("Machine Learning Based Survival Analysis")

    col_intro, col_visual = st.columns([3, 2], gap="large")
    with col_intro:
        st.write(
            "On April 15, 1912, the RMS Titanic sank on her maiden voyage across the North Atlantic. "
            "This interactive Machine Learning application analyzes real passenger manifest records—"
            "including ticket class, age, gender, family size, fare, and embarkation port—to "
            "estimate survival probability using a leak-free Scikit-learn classification pipeline."
        )
        if st.button("Start Prediction", type="primary"):
            st.session_state.page = "Passenger Information"
            st.rerun()

    with col_visual:
        # Clean Titanic survival breakdown chart from the real training manifest
        if metrics_data and "eda" in metrics_data:
            by_class = metrics_data["eda"]["survival_by_class"]
            chart_df = pd.DataFrame(
                [
                    {
                        "Class": f"Class {cls}",
                        "Survival Rate (%)": round(vals["rate"] * 100, 1),
                    }
                    for cls, vals in by_class.items()
                ]
            )
            fig = px.bar(
                chart_df,
                x="Class",
                y="Survival Rate (%)",
                color="Class",
                color_discrete_sequence=["#0B1F3A", "#1D4ED8", "#64748B"],
                title="Historical Survival Rate by Ticket Class",
            )
            fig.update_layout(
                showlegend=False,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=260,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    if metrics_data:
        selected_name = metrics_data["selected_model"]
        selected_metrics = metrics_data["models"][selected_name]
        train_count = metrics_data["train_samples"]
        total_count = metrics_data["eda"]["total_passengers"]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Training Passengers</div>'
                f'<div class="metric-value">{train_count}</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Total Dataset Rows</div>'
                f'<div class="metric-value">{total_count}</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Selected Model</div>'
                f'<div class="metric-value" style="font-size:20px;">{selected_name}</div></div>',
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Test Accuracy</div>'
                f'<div class="metric-value">{selected_metrics["accuracy"] * 100:.1f}%</div></div>',
                unsafe_allow_html=True,
            )


def render_passenger_form(model):
    """Page 2: Passenger Information."""
    st.title("Passenger Information")
    st.write("Enter passenger manifest details to run real-time classification using the trained pipeline.")

    if model is None:
        st.error(
            "Model file (`model.joblib`) was not found. Please run `python train_model.py` "
            "in the project directory to train and export the model before making predictions."
        )
        return

    with st.form("passenger_prediction_form"):
        col1, col2 = st.columns(2, gap="large")

        with col1:
            pclass_label = st.selectbox(
                "Passenger Class",
                options=["First Class (1st)", "Second Class (2nd)", "Third Class (3rd)"],
                index=0,
            )
            pclass_map = {
                "First Class (1st)": 1,
                "Second Class (2nd)": 2,
                "Third Class (3rd)": 3,
            }
            pclass = pclass_map[pclass_label]

            gender_label = st.radio("Gender", options=["Female", "Male"], horizontal=True)
            sex = gender_label.lower()

            age = st.slider("Age (Years)", min_value=1, max_value=80, value=29)

        with col2:
            fare = st.number_input(
                "Ticket Fare (British Pounds £)",
                min_value=0.0,
                max_value=600.0,
                value=32.20,
                step=1.0,
            )
            sibsp = st.number_input(
                "Number of Siblings / Spouses Aboard",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
            )
            parch = st.number_input(
                "Number of Parents / Children Aboard",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
            )
            embarked_label = st.selectbox(
                "Embarkation Port",
                options=["Southampton", "Cherbourg", "Queenstown"],
                index=0,
            )
            embarked_map = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
            embarked = embarked_map[embarked_label]

        submitted = st.form_submit_button("Predict Survival", type="primary")

    if submitted:
        is_valid, error_msg = validate_passenger_inputs(
            pclass, sex, age, fare, int(sibsp), int(parch), embarked
        )
        if not is_valid:
            st.warning(error_msg)
            return

        input_df = pd.DataFrame(
            [
                {
                    "Pclass": pclass,
                    "Sex": sex,
                    "Age": float(age),
                    "Fare": float(fare),
                    "SibSp": int(sibsp),
                    "Parch": int(parch),
                    "Embarked": embarked,
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        try:
            prediction = int(model.predict(input_df)[0])
            survival_prob = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                survival_prob = float(probabilities[1])

            st.session_state.passenger_input = {
                "Passenger Class": pclass_label,
                "Gender": gender_label,
                "Age": age,
                "Ticket Fare": f"£{fare:.2f}",
                "Siblings / Spouses": int(sibsp),
                "Parents / Children": int(parch),
                "Embarkation Port": embarked_label,
            }
            st.session_state.prediction_result = {
                "survived": prediction == 1,
                "probability": survival_prob,
            }
            st.session_state.page = "Prediction Results"
            st.rerun()
        except Exception:
            st.error(
                "Unable to complete prediction for the entered values. "
                "Please verify your inputs and try again."
            )


def render_prediction_results():
    """Page 3: Prediction Results."""
    st.title("Prediction Results")

    result = st.session_state.get("prediction_result")
    passenger = st.session_state.get("passenger_input")

    if not result or not passenger:
        st.info("No prediction has been run yet. Complete the Passenger Information form first.")
        if st.button("Go to Passenger Information", type="primary"):
            st.session_state.page = "Passenger Information"
            st.rerun()
        return

    survived = result["survived"]
    prob = result["probability"]

    if survived:
        st.success("Predicted Outcome: Survived — The model classifies this passenger as likely to survive.")
    else:
        st.warning("Predicted Outcome: Did Not Survive — The model classifies this passenger as unlikely to survive.")

    col_gauge, col_details = st.columns([1, 1], gap="large")

    with col_gauge:
        if prob is not None:
            prob_pct = prob * 100
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_pct,
                    number={"suffix": "%", "font": {"size": 42, "color": "#0B1F3A"}},
                    title={"text": "Model Survival Probability", "font": {"size": 16}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#16A34A" if survived else "#DC2626"},
                        "bgcolor": "#E2E8F0",
                        "threshold": {
                            "line": {"color": "#0B1F3A", "width": 3},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                )
            )
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Probability scores are unavailable because the selected model does not expose `predict_proba()`.")

    with col_details:
        st.subheader("Passenger Profile Summary")
        for key, val in passenger.items():
            st.write(f"**{key}:** {val}")

        st.subheader("Interpretation")
        if prob is not None:
            st.write(
                f"The trained pipeline estimated a **{prob * 100:.1f}%** probability of survival "
                f"(and **{(1 - prob) * 100:.1f}%** probability of non-survival). "
                "Passenger gender, ticket class, fare tier, and age are the strongest historical drivers "
                "learned from the training manifest."
            )

    if st.button("Reset Prediction"):
        st.session_state.prediction_result = None
        st.session_state.passenger_input = None
        st.session_state.page = "Passenger Information"
        st.rerun()


def render_model_performance(metrics_data: dict | None):
    """Page 4: Model Performance."""
    st.title("Model Performance")

    if not metrics_data:
        st.error(
            "Evaluation metrics (`model_metrics.json`) were not found. "
            "Run `python train_model.py` to generate real evaluation results."
        )
        return

    models = metrics_data["models"]
    selected_model = st.selectbox(
        "Inspect Evaluated Model",
        options=list(models.keys()),
        index=list(models.keys()).index(metrics_data["selected_model"]),
    )
    m = models[selected_model]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{m['precision'] * 100:.2f}%")
    c3.metric("Recall", f"{m['recall'] * 100:.2f}%")
    c4.metric("F1-Score", f"{m['f1_score'] * 100:.2f}%")
    c5.metric("ROC-AUC", f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A")

    st.markdown("---")
    col_cm, col_roc = st.columns(2, gap="large")

    with col_cm:
        st.subheader("Confusion Matrix")
        cm = m["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted: Did Not Survive", "Predicted: Survived"],
            y=["Actual: Did Not Survive", "Actual: Survived"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_roc:
        st.subheader("ROC Curve")
        if m.get("roc_curve"):
            roc_df = pd.DataFrame(m["roc_curve"])
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=roc_df["fpr"],
                    y=roc_df["tpr"],
                    mode="lines",
                    name=f"{selected_model} (AUC = {m['roc_auc']:.3f})",
                    line=dict(color="#0B1F3A", width=3),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line=dict(color="#94A3B8", dash="dash"),
                )
            )
            fig_roc.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_roc, use_container_width=True)
        else:
            st.info("ROC curve is unavailable for this model.")

    st.subheader("Classification Report")
    report_rows = []
    for label in ["Did Not Survive", "Survived", "macro avg", "weighted avg"]:
        if label in m["classification_report"]:
            row = m["classification_report"][label]
            report_rows.append(
                {
                    "Class / Average": label,
                    "Precision": round(row["precision"], 4),
                    "Recall": round(row["recall"], 4),
                    "F1-Score": round(row["f1-score"], 4),
                    "Support": int(row["support"]),
                }
            )
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

    st.subheader("Model Comparison Summary")
    comp_rows = [
        {
            "Model": name,
            "Selected": "Yes" if name == metrics_data["selected_model"] else "No",
            "Accuracy": f"{vals['accuracy'] * 100:.2f}%",
            "Precision": f"{vals['precision'] * 100:.2f}%",
            "Recall": f"{vals['recall'] * 100:.2f}%",
            "F1-Score": f"{vals['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{vals['roc_auc']:.4f}" if vals["roc_auc"] is not None else "N/A",
        }
        for name, vals in models.items()
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


def render_about_page():
    """Page 5: About Project."""
    st.title("About Project")

    st.subheader("Project Overview")
    st.write(
        "The Titanic Survival Prediction application demonstrates an end-to-end supervised "
        "Machine Learning workflow—from raw passenger manifest cleaning and leak-free preprocessing "
        "to model comparison, evaluation, serialization, and interactive web deployment."
    )

    st.subheader("Problem Statement")
    st.write(
        "Given demographic and ticketing attributes of an RMS Titanic passenger (class, sex, age, "
        "fare, family aboard, and embarkation port), predict the binary outcome of survival."
    )

    st.subheader("Proposed Solution & Machine Learning Algorithm")
    st.write(
        "We start with a Decision Tree Classifier as an interpretable baseline and benchmark it "
        "against Logistic Regression and a Random Forest Classifier. All preprocessing—median "
        "imputation, standard scaling, and one-hot encoding—is wrapped in a Scikit-learn Pipeline "
        "and ColumnTransformer fitted strictly on the training split to prevent data leakage."
    )

    st.subheader("Technologies Used")
    st.markdown(
        "- **Python 3.11** — Core programming language\n"
        "- **Scikit-learn** — Pipeline preprocessing, training, and evaluation\n"
        "- **Pandas & NumPy** — Data manipulation and numerical arrays\n"
        "- **Joblib** — Model serialization (`model.joblib`)\n"
        "- **Streamlit & Plotly** — Interactive web interface and data visualization"
    )

    st.subheader("Limitations")
    st.write(
        "Predictions reflect patterns observed in the historical 1912 manifest (891 labeled rows) "
        "and contain missing values in recorded ages. Probabilistic estimates should be interpreted "
        "as historical statistical modeling rather than deterministic outcomes."
    )


def main():
    initialize_session_state()
    model = load_trained_model()
    metrics_data = load_evaluation_metrics()

    with st.sidebar:
        st.markdown("## Titanic ML Studio")
        st.caption("Survival Classification Pipeline")
        st.markdown("---")
        pages = [
            "Home Dashboard",
            "Passenger Information",
            "Prediction Results",
            "Model Performance",
            "About Project",
        ]
        selected = st.radio(
            "Navigation",
            options=pages,
            index=pages.index(st.session_state.page),
            label_visibility="collapsed",
        )
        if selected != st.session_state.page:
            st.session_state.page = selected
            st.rerun()

    if st.session_state.page == "Home Dashboard":
        render_home_page(metrics_data)
    elif st.session_state.page == "Passenger Information":
        render_passenger_form(model)
    elif st.session_state.page == "Prediction Results":
        render_prediction_results()
    elif st.session_state.page == "Model Performance":
        render_model_performance(metrics_data)
    elif st.session_state.page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
