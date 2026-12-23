
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading tourism dataset...")

df = pd.read_csv(DATA_FILE)

print("Original dataset:", df.shape)


# --------------------------------------------------
# 3. Create a monthly time period
# --------------------------------------------------

df["VisitPeriod"] = (
    df["VisitYear"] * 12 + df["VisitMonth"]
)

# TransactionId is used only to make ordering deterministic
# within the same month. It is NOT treated as a true timestamp.
df = df.sort_values(
    ["UserId", "VisitPeriod", "TransactionId"]
).copy()


# --------------------------------------------------
# 4. Create historical visitor features
# --------------------------------------------------

print("\nCreating historical visitor features...")

visitor_groups = df.groupby("UserId", sort=False)

df["PreviousTransactionCount"] = (
    visitor_groups.cumcount()
)

df["PreviousRatingSum"] = (
    visitor_groups["Rating"].cumsum() - df["Rating"]
)

df["PreviousAverageRating"] = (
    df["PreviousRatingSum"]
    / df["PreviousTransactionCount"].replace(0, np.nan)
)

df["PreviousAverageRating"] = (
    df["PreviousAverageRating"].fillna(df["Rating"].mean())
)

# Previous rating information is not used for a visitor's
# first transaction.
df["HasRatingHistory"] = (
    df["PreviousTransactionCount"] > 0
).astype(int)


# --------------------------------------------------
# 5. Keep records that have historical information
# --------------------------------------------------

model_df = df[
    df["PreviousTransactionCount"] > 0
].copy()

print("Records with prior visitor history:", len(model_df))


# --------------------------------------------------
# 6. Define prediction features
# --------------------------------------------------

features = [
    "VisitYear",
    "VisitMonth",
    "VisitModeLabel",
    "Attraction",
    "AttractionCategory",
    "AttractionCityName",
    "AttractionCountry",
    "PreviousTransactionCount",
    "PreviousAverageRating",
]

features = [
    col for col in features
    if col in model_df.columns
]

target = "Rating"

# Use a chronological holdout rather than a random split.
cutoff = model_df["VisitPeriod"].quantile(0.80)

train_df = model_df[
    model_df["VisitPeriod"] <= cutoff
].copy()

test_df = model_df[
    model_df["VisitPeriod"] > cutoff
].copy()

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("Training records:", len(train_df))
print("Testing records:", len(test_df))


# --------------------------------------------------
# 7. Build regression pipeline
# --------------------------------------------------

numeric_features = [
    col for col in features
    if pd.api.types.is_numeric_dtype(model_df[col])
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

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=150,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# --------------------------------------------------
# 8. Train and evaluate
# --------------------------------------------------

print("\nTraining temporal rating model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n" + "=" * 55)
print("TEMPORAL RATING MODEL RESULTS")
print("=" * 55)

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")


# --------------------------------------------------
# 9. Compare against overall mean baseline
# --------------------------------------------------

baseline_predictions = np.full(
    len(y_test),
    y_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(
    y_test, baseline_predictions
)

print("\nBaseline results:")
print(f"MAE: {baseline_mae:.4f}")
print(f"RMSE: {baseline_rmse:.4f}")
print(f"R-squared: {baseline_r2:.4f}")


# --------------------------------------------------
# 10. Save results
# --------------------------------------------------

results = pd.DataFrame(
    [
        {
            "Model": "Temporal Random Forest",
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        },
        {
            "Model": "Training Mean Baseline",
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "R2": baseline_r2,
        },
    ]
)

results.to_csv(
    OUTPUT_DIR / "temporal_rating_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
print(OUTPUT_DIR / "temporal_rating_comparison.csv")
