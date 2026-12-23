
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
MODEL_DIR = PROJECT_ROOT / "src" / "models" / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading tourism master dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")


# --------------------------------------------------
# 3. Define model features
# --------------------------------------------------

# We exclude IDs and Rating from classification features.
# Rating is the target of the regression model.

classification_features = [
    "VisitYear",
    "VisitMonth",
    "Continent",
    "Region",
    "Country",
    "CityName",
    "Attraction",
    "AttractionCategory",
    "AttractionCityName",
    "AttractionCountry",
]

regression_features = [
    "VisitYear",
    "VisitMonth",
    "VisitModeLabel",
    "Continent",
    "Region",
    "Country",
    "CityName",
    "Attraction",
    "AttractionCategory",
    "AttractionCityName",
    "AttractionCountry",
]

classification_features = [
    col for col in classification_features if col in df.columns
]

regression_features = [
    col for col in regression_features if col in df.columns
]


# --------------------------------------------------
# 4. Reusable preprocessing pipeline
# --------------------------------------------------

def create_preprocessor(features):
    numeric_features = [
        col for col in features
        if pd.api.types.is_numeric_dtype(df[col])
    ]

    categorical_features = [
        col for col in features
        if col not in numeric_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


# --------------------------------------------------
# 5. Classification: Predict VisitMode
# --------------------------------------------------

print("\n" + "=" * 55)
print("CLASSIFICATION MODEL: VISIT MODE")
print("=" * 55)

X_class = df[classification_features]
y_class = df["VisitModeLabel"]

X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_class,
)

classification_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor(classification_features)),
        (
            "model",
            RandomForestClassifier(
                n_estimators=150,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1,
            ),
        ),
    ]
)

print("Training classification model...")

classification_pipeline.fit(X_train, y_train)

class_predictions = classification_pipeline.predict(X_test)

class_accuracy = accuracy_score(y_test, class_predictions)
class_macro_f1 = f1_score(
    y_test, class_predictions, average="macro"
)
class_weighted_f1 = f1_score(
    y_test, class_predictions, average="weighted"
)

print(f"\nAccuracy: {class_accuracy:.4f}")
print(f"Macro F1-score: {class_macro_f1:.4f}")
print(f"Weighted F1-score: {class_weighted_f1:.4f}")

print("\nClassification report:")
class_report = classification_report(
    y_test,
    class_predictions,
    zero_division=0,
)
print(class_report)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, class_predictions))

joblib.dump(
    classification_pipeline,
    MODEL_DIR / "visit_mode_classifier.joblib",
)


# --------------------------------------------------
# 6. Regression: Predict Rating
# --------------------------------------------------

print("\n" + "=" * 55)
print("REGRESSION MODEL: ATTRACTION RATING")
print("=" * 55)

X_reg = df[regression_features]
y_reg = df["Rating"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

regression_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor(regression_features)),
        (
            "model",
            RandomForestRegressor(
                n_estimators=150,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

print("Training regression model...")

regression_pipeline.fit(X_train_reg, y_train_reg)

reg_predictions = regression_pipeline.predict(X_test_reg)

reg_mae = mean_absolute_error(y_test_reg, reg_predictions)
reg_rmse = np.sqrt(mean_squared_error(y_test_reg, reg_predictions))
reg_r2 = r2_score(y_test_reg, reg_predictions)

print(f"\nMAE: {reg_mae:.4f}")
print(f"RMSE: {reg_rmse:.4f}")
print(f"R-squared: {reg_r2:.4f}")

joblib.dump(
    regression_pipeline,
    MODEL_DIR / "rating_regressor.joblib",
)


# --------------------------------------------------
# 7. Save model evaluation results
# --------------------------------------------------

results = {
    "classification": {
        "target": "VisitModeLabel",
        "features": classification_features,
        "accuracy": float(class_accuracy),
        "macro_f1": float(class_macro_f1),
        "weighted_f1": float(class_weighted_f1),
    },
    "regression": {
        "target": "Rating",
        "features": regression_features,
        "mae": float(reg_mae),
        "rmse": float(reg_rmse),
        "r2": float(reg_r2),
    },
}

results_file = REPORT_DIR / "model_evaluation.json"

with open(results_file, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)


print("\n" + "=" * 55)
print("MODEL TRAINING COMPLETED")
print("=" * 55)

print(f"Classification model: {MODEL_DIR / 'visit_mode_classifier.joblib'}")
print(f"Regression model: {MODEL_DIR / 'rating_regressor.joblib'}")
print(f"Evaluation report: {results_file}")
