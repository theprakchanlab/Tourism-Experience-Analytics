
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading tourism dataset...")

df = pd.read_csv(DATA_FILE)

# Remove records without a rating or attraction.
df = df.dropna(subset=["Rating", "Attraction"]).copy()

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. Train-test split
# --------------------------------------------------

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_STATE
)

y_train = train_df["Rating"]
y_test = test_df["Rating"]

print("Training records:", len(train_df))
print("Testing records:", len(test_df))


# --------------------------------------------------
# 4. Baseline 1: Overall average rating
# --------------------------------------------------

print("\nCalculating overall-average baseline...")

overall_mean = y_train.mean()

overall_predictions = np.full(
    shape=len(test_df),
    fill_value=overall_mean
)


# --------------------------------------------------
# 5. Baseline 2: Attraction average rating
# --------------------------------------------------

print("Calculating attraction-average baseline...")

attraction_means = (
    train_df.groupby("Attraction")["Rating"].mean()
)

attraction_predictions = (
    test_df["Attraction"]
    .map(attraction_means)
    .fillna(overall_mean)
    .to_numpy()
)


# --------------------------------------------------
# 6. Random Forest model
# --------------------------------------------------

print("Preparing Random Forest model...")

features = [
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

features = [col for col in features if col in df.columns]

X_train = train_df[features]
X_test = test_df[features]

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
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ]
)

print("Training Random Forest...")

model.fit(X_train, y_train)

rf_predictions = model.predict(X_test)


# --------------------------------------------------
# 7. Evaluation function
# --------------------------------------------------

def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4)
    }


# --------------------------------------------------
# 8. Compare all three approaches
# --------------------------------------------------

results = pd.DataFrame(
    [
        evaluate_model(
            "Overall Average Baseline",
            y_test,
            overall_predictions
        ),
        evaluate_model(
            "Attraction Average Baseline",
            y_test,
            attraction_predictions
        ),
        evaluate_model(
            "Random Forest",
            y_test,
            rf_predictions
        )
    ]
)

print("\n" + "=" * 65)
print("RATING MODEL COMPARISON")
print("=" * 65)

print(results.to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "rating_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")
print(OUTPUT_DIR / "rating_model_comparison.csv")
