from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END_YEAR = 2018

RANDOM_STATE = 42

print("Loading tourism dataset...")

df = pd.read_csv(DATA_FILE)

df["VisitPeriod"] = df["VisitYear"] * 12 + df["VisitMonth"]

df = df.sort_values(
    ["VisitPeriod", "UserId"]
).reset_index(drop=True)


# --------------------------------------------------
# 2. Chronological train-test split
# --------------------------------------------------

train_df = df[df["VisitYear"] <= TRAIN_END_YEAR].copy()

test_df = df[df["VisitYear"] > TRAIN_END_YEAR].copy()

print("\nDataset split")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nTraining years:")
print(train_df["VisitYear"].value_counts().sort_index())

print("\nTesting years:")
print(test_df["VisitYear"].value_counts().sort_index())


# --------------------------------------------------
# 3. Define baseline features
# --------------------------------------------------

baseline_features = [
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

baseline_features = [
    col for col in baseline_features
    if col in df.columns
]


# --------------------------------------------------
# 4. Historical feature engineering
# --------------------------------------------------

print("\nCreating leakage-safe historical features...")

# Aggregate only training labels.
train_monthly = (
    train_df.groupby(
        ["UserId", "VisitPeriod", "VisitModeLabel"]
    )
    .size()
    .unstack(fill_value=0)
)

all_modes = sorted(df["VisitModeLabel"].unique())

train_monthly = train_monthly.reindex(
    columns=all_modes,
    fill_value=0,
)

# Historical counts strictly before each month.
train_previous_counts = (
    train_monthly.groupby(level="UserId").cumsum()
    - train_monthly
)

train_previous_total = train_previous_counts.sum(axis=1)

train_majority = train_previous_counts.idxmax(axis=1)

train_majority = train_majority.where(
    train_previous_total > 0,
    "New_User",
)

train_mode_share = (
    train_previous_counts.max(axis=1)
    / train_previous_total.replace(0, np.nan)
).fillna(0)

train_history = pd.DataFrame({
    "UserId": train_previous_counts.index.get_level_values("UserId"),
    "VisitPeriod": train_previous_counts.index.get_level_values("VisitPeriod"),
    "PreviousVisitCount": train_previous_total.values,
    "HistoricalMajorityMode": train_majority.values,
    "HistoricalModeShare": train_mode_share.values,
})

# Historical features for training rows.
train_df = train_df.merge(
    train_history,
    on=["UserId", "VisitPeriod"],
    how="left",
)

# For test rows, start with all training history.
training_counts_by_user = (
    train_df.groupby("UserId")["VisitModeLabel"]
    .value_counts()
    .unstack(fill_value=0)
    .reindex(columns=all_modes, fill_value=0)
)

# Process test months in chronological order.
test_history_records = []

test_months = sorted(test_df["VisitPeriod"].unique())

for period in test_months:

    current_month = test_df[
        test_df["VisitPeriod"] == period
    ]

    for user_id in current_month["UserId"].unique():

        if user_id in training_counts_by_user.index:
            counts = training_counts_by_user.loc[user_id].copy()
        else:
            counts = pd.Series(0, index=all_modes)

        previous_count = int(counts.sum())

        if previous_count > 0:
            majority_mode = counts.idxmax()
            mode_share = float(counts.max() / previous_count)
        else:
            majority_mode = "New_User"
            mode_share = 0.0

        test_history_records.append({
            "UserId": user_id,
            "VisitPeriod": period,
            "PreviousVisitCount": previous_count,
            "HistoricalMajorityMode": majority_mode,
            "HistoricalModeShare": mode_share,
        })

    # Only after generating current-month features do we
    # add current-month labels for future months.
    current_counts = (
        current_month.groupby(
            ["UserId", "VisitModeLabel"]
        ).size().unstack(fill_value=0)
    )

    current_counts = current_counts.reindex(
        columns=all_modes,
        fill_value=0,
    )

    for user_id, row in current_counts.iterrows():

        if user_id not in training_counts_by_user.index:
            training_counts_by_user.loc[user_id] = 0

        training_counts_by_user.loc[user_id] += row


test_history = pd.DataFrame(test_history_records)

test_df = test_df.merge(
    test_history,
    on=["UserId", "VisitPeriod"],
    how="left",
)

# Add explicit returning-user indicator.
train_df["IsReturningUser"] = (
    train_df["PreviousVisitCount"] > 0
).astype(int)

test_df["IsReturningUser"] = (
    test_df["PreviousVisitCount"] > 0
).astype(int)

history_features = baseline_features + [
    "PreviousVisitCount",
    "HistoricalMajorityMode",
    "HistoricalModeShare",
    "IsReturningUser",
]


# --------------------------------------------------
# 5. Reusable model pipeline
# --------------------------------------------------

def build_model(features):

    numeric_features = [
        col for col in features
        if pd.api.types.is_numeric_dtype(train_df[col])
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
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent"),
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                ]),
                categorical_features,
            ),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1,
            ),
        ),
    ])


# --------------------------------------------------
# 6. Train baseline model
# --------------------------------------------------

print("\nTraining baseline Random Forest...")

baseline_model = build_model(baseline_features)

baseline_model.fit(
    train_df[baseline_features],
    train_df["VisitModeLabel"],
)

baseline_predictions = baseline_model.predict(
    test_df[baseline_features]
)


# --------------------------------------------------
# 7. Train historical model
# --------------------------------------------------

print("Training historical Random Forest...")

history_model = build_model(history_features)

history_model.fit(
    train_df[history_features],
    train_df["VisitModeLabel"],
)

history_predictions = history_model.predict(
    test_df[history_features]
)


# --------------------------------------------------
# 8. Historical majority-mode baseline
# --------------------------------------------------

majority_predictions = test_df[
    "HistoricalMajorityMode"
].copy()

# New users receive the most common training class.
training_majority = train_df[
    "VisitModeLabel"
].mode().iloc[0]

majority_predictions = majority_predictions.replace(
    "New_User",
    training_majority,
)


# --------------------------------------------------
# 9. Evaluation function
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    return {
        "Model": name,
        "Accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "Macro_F1": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "Weighted_F1": float(
            f1_score(
                actual,
                predicted,
                average="weighted",
                zero_division=0,
            )
        ),
    }


results = [
    evaluate_model(
        "Baseline Random Forest",
        test_df["VisitModeLabel"],
        baseline_predictions,
    ),
    evaluate_model(
        "Historical Random Forest",
        test_df["VisitModeLabel"],
        history_predictions,
    ),
    evaluate_model(
        "Historical Majority Baseline",
        test_df["VisitModeLabel"],
        majority_predictions,
    ),
]

results_df = pd.DataFrame(results)

print("\nOVERALL MODEL COMPARISON")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 10. Returning and new user evaluation
# --------------------------------------------------

segment_results = []

for segment, mask in [
    ("Returning Users", test_df["IsReturningUser"] == 1),
    ("New Users", test_df["IsReturningUser"] == 0),
]:

    if mask.sum() == 0:
        continue

    actual = test_df.loc[mask, "VisitModeLabel"]

    for model_name, predictions in [
        ("Baseline Random Forest", baseline_predictions),
        ("Historical Random Forest", history_predictions),
        ("Historical Majority Baseline", majority_predictions),
    ]:

        predicted = predictions[mask.to_numpy()]

        segment_results.append({
            "Segment": segment,
            "Model": model_name,
            "Records": int(mask.sum()),
            "Accuracy": float(
                accuracy_score(actual, predicted)
            ),
            "Macro_F1": float(
                f1_score(
                    actual,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            ),
            "Weighted_F1": float(
                f1_score(
                    actual,
                    predicted,
                    average="weighted",
                    zero_division=0,
                )
            ),
        })

segments_df = pd.DataFrame(segment_results)

print("\nSEGMENT PERFORMANCE")
print(segments_df.to_string(index=False))


# --------------------------------------------------
# 11. Detailed classification reports
# --------------------------------------------------

baseline_report = classification_report(
    test_df["VisitModeLabel"],
    baseline_predictions,
    zero_division=0,
)

history_report = classification_report(
    test_df["VisitModeLabel"],
    history_predictions,
    zero_division=0,
)

print("\nBASELINE CLASSIFICATION REPORT")
print(baseline_report)

print("\nHISTORICAL CLASSIFICATION REPORT")
print(history_report)


# --------------------------------------------------
# 12. Save reports
# --------------------------------------------------

results_df.to_csv(
    REPORT_DIR / "temporal_user_history_comparison.csv",
    index=False,
)

segments_df.to_csv(
    REPORT_DIR / "temporal_user_history_segments.csv",
    index=False,
)

with open(
    REPORT_DIR / "temporal_user_history_reports.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write("BASELINE MODEL\n")
    file.write(baseline_report)

    file.write("\n\nHISTORICAL MODEL\n")
    file.write(history_report)

summary = {
    "training_records": int(len(train_df)),
    "testing_records": int(len(test_df)),
    "training_years": "2013-2018",
    "testing_years": "2019-2022",
    "results": results,
}

with open(
    REPORT_DIR / "temporal_user_history_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)


print("\nTemporal validation completed.")
print("Reports saved in:", REPORT_DIR)
