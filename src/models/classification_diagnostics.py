from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. Define classification features
# --------------------------------------------------

features = [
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

features = [col for col in features if col in df.columns]

X = df[features]
y = df["VisitModeLabel"]


# --------------------------------------------------
# 4. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)


# --------------------------------------------------
# 5. Preprocessing
# --------------------------------------------------

numeric_features = [
    col for col in features
    if pd.api.types.is_numeric_dtype(df[col])
]

categorical_features = [
    col for col in features
    if col not in numeric_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_features,
        ),
    ]
)


# --------------------------------------------------
# 6. Train classifier
# --------------------------------------------------

print("\nTraining Random Forest classifier...")

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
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

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)


# --------------------------------------------------
# 7. Classification metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test, predictions, average="macro"
)

weighted_f1 = f1_score(
    y_test, predictions, average="weighted"
)

print("\nAccuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))


# --------------------------------------------------
# 8. Classification report
# --------------------------------------------------

report = classification_report(
    y_test,
    predictions,
    zero_division=0,
)

print("\nClassification Report:\n")
print(report)

report_file = REPORT_DIR / "classification_report.txt"

with open(report_file, "w", encoding="utf-8") as file:
    file.write(report)


# --------------------------------------------------
# 9. Confusion matrix
# --------------------------------------------------

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels,
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels,
)

print("\nConfusion Matrix:\n")
print(cm_df)

cm_df.to_csv(
    REPORT_DIR / "classification_confusion_matrix.csv"
)


# --------------------------------------------------
# 10. Confusion matrix visualisation
# --------------------------------------------------

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm_df,
    annot=True,
    fmt="d",
    cmap="Blues",
)

plt.title("Visit Mode Classification - Confusion Matrix")
plt.xlabel("Predicted Visit Mode")
plt.ylabel("Actual Visit Mode")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "classification_confusion_matrix.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 11. Save summary
# --------------------------------------------------

summary = pd.DataFrame(
    {
        "Metric": ["Accuracy", "Macro F1", "Weighted F1"],
        "Score": [accuracy, macro_f1, weighted_f1],
    }
)

summary.to_csv(
    REPORT_DIR / "classification_diagnostics_summary.csv",
    index=False,
)


print("\nClassification diagnostics completed!")
print("Reports saved in:", REPORT_DIR)
