"""
Titanic Survival Prediction - Model Training Pipeline
---------------------------------------------------
Loads the Titanic dataset, performs exploratory checks, prevents data leakage
by fitting preprocessing exclusively on the training split, compares Decision Tree,
Logistic Regression, and Random Forest classifiers, and exports the best pipeline
using joblib.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Exact feature names and order expected by both training and inference
FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "Fare", "SibSp", "Parch", "Embarked"]
TARGET_COLUMN = "Survived"
NUMERIC_FEATURES = ["Age", "Fare", "SibSp", "Parch"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked"]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the Titanic CSV dataset from disk."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def compute_eda_summary(df: pd.DataFrame) -> dict:
    """Compute real Exploratory Data Analysis summary statistics."""
    total_passengers = int(len(df))
    survived_count = int(df[TARGET_COLUMN].sum())
    not_survived_count = int(total_passengers - survived_count)

    survival_by_class = {}
    for pclass in [1, 2, 3]:
        subset = df[df["Pclass"] == pclass]
        survival_by_class[str(pclass)] = {
            "total": int(len(subset)),
            "survived": int(subset[TARGET_COLUMN].sum()),
            "rate": round(float(subset[TARGET_COLUMN].mean()), 4),
        }

    survival_by_sex = {}
    for sex in ["female", "male"]:
        subset = df[df["Sex"] == sex]
        survival_by_sex[sex] = {
            "total": int(len(subset)),
            "survived": int(subset[TARGET_COLUMN].sum()),
            "rate": round(float(subset[TARGET_COLUMN].mean()), 4),
        }

    return {
        "total_passengers": total_passengers,
        "survived_count": survived_count,
        "not_survived_count": not_survived_count,
        "overall_survival_rate": round(float(df[TARGET_COLUMN].mean()), 4),
        "missing_values": {col: int(df[col].isna().sum()) for col in FEATURE_COLUMNS},
        "survival_by_class": survival_by_class,
        "survival_by_sex": survival_by_sex,
    }


def build_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_pipeline(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate a fitted classification pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    supports_proba = hasattr(pipeline, "predict_proba")

    y_prob = pipeline.predict_proba(X_test)[:, 1] if supports_proba else None
    roc_auc = float(roc_auc_score(y_test, y_prob)) if y_prob is not None else None

    roc_points = []
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_points = [
            {"fpr": round(float(fp), 4), "tpr": round(float(tp), 4)}
            for fp, tp in zip(fpr, tpr)
        ]

    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Did Not Survive", "Survived"],
        output_dict=True,
    )

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "supports_predict_proba": supports_proba,
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curve": roc_points,
    }


def extract_feature_importances(pipeline: Pipeline) -> list[dict]:
    """Extract feature names and importance scores from the fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = list(preprocessor.get_feature_names_out())
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        raw = np.abs(classifier.coef_[0])
        importances = raw / raw.sum() if raw.sum() > 0 else raw
    else:
        importances = np.zeros(len(clean_names))

    ranked = sorted(
        [
            {"feature": fname, "importance": round(float(score), 4)}
            for fname, score in zip(clean_names, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked


def train_and_select_best_model(
    base_dir: Path = Path(__file__).resolve().parent,
) -> dict:
    """Train candidate models, select the best one, and save model.joblib."""
    data_path = base_dir / "data" / "titanic.csv"
    df = load_dataset(data_path)

    eda_summary = compute_eda_summary(df)

    # Prepare features and target
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int)

    # Split BEFORE fitting preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidate_classifiers = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=5, random_state=42
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=7, min_samples_leaf=3, random_state=42
        ),
    }

    comparison_results = {}
    trained_pipelines = {}

    for name, clf in candidate_classifiers.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        # Fit exclusively on training split
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        comparison_results[name] = evaluate_pipeline(pipeline, X_test, y_test)
        comparison_results[name]["feature_importances"] = extract_feature_importances(
            pipeline
        )

    # Select best model prioritizing ROC-AUC, then F1-score, then Accuracy
    best_model_name = max(
        comparison_results.keys(),
        key=lambda m: (
            comparison_results[m]["roc_auc"] or 0.0,
            comparison_results[m]["f1_score"],
            comparison_results[m]["accuracy"],
        ),
    )
    best_pipeline = trained_pipelines[best_model_name]

    # Save complete fitted preprocessing + prediction pipeline
    model_path = base_dir / "model.joblib"
    joblib.dump(best_pipeline, model_path)

    metadata_payload = {
        "selected_model": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "eda": eda_summary,
        "models": comparison_results,
    }

    metrics_path = base_dir / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    for name, metrics in comparison_results.items():
        print(
            f"{name:20s} -> Accuracy: {metrics['accuracy']:.4f}, "
            f"Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, "
            f"F1: {metrics['f1_score']:.4f}, ROC-AUC: {metrics['roc_auc']}"
        )
    print(f"\nSelected best model: {best_model_name}")
    print(f"Saved pipeline to: {model_path}")
    print(f"Saved metrics to:  {metrics_path}")

    return metadata_payload


if __name__ == "__main__":
    train_and_select_best_model()
