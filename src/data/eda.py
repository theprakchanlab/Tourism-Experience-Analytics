
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load master dataset
# --------------------------------------------------

print("Loading master dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")
print(f"Total transactions: {len(df):,}")
print(f"Unique visitors: {df['UserId'].nunique():,}")
print(f"Unique attractions: {df['AttractionId'].nunique():,}")


# --------------------------------------------------
# 3. Attraction popularity
# --------------------------------------------------

print("\n1. Analysing attraction popularity...")

attraction_popularity = (
    df.groupby("Attraction")["TransactionId"]
    .count()
    .sort_values(ascending=False)
)

print("\nTop 10 most visited attractions:")
print(attraction_popularity.head(10).to_string())

plt.figure(figsize=(12, 7))

attraction_popularity.head(10).sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Most Visited Attractions")
plt.xlabel("Number of Transactions")
plt.ylabel("Attraction")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "top_10_attractions.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 4. Visitor behaviour by visit mode
# --------------------------------------------------

print("\n2. Analysing visitor segments...")

visit_mode_counts = (
    df["VisitModeLabel"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\nTransactions by visit mode:")
print(visit_mode_counts.to_string())

plt.figure(figsize=(9, 6))

visit_mode_counts.plot(
    kind="bar"
)

plt.title("Visitor Distribution by Visit Mode")
plt.xlabel("Visit Mode")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "visit_mode_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 5. Rating analysis
# --------------------------------------------------

print("\n3. Analysing visitor ratings...")

rating_counts = (
    df["Rating"]
    .value_counts()
    .sort_index()
)

print("\nRating distribution:")
print(rating_counts.to_string())

print(f"\nAverage visitor rating: {df['Rating'].mean():.2f}")

plt.figure(figsize=(9, 6))

rating_counts.plot(
    kind="bar"
)

plt.title("Distribution of Attraction Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rating_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 6. Average rating by visit mode
# --------------------------------------------------

print("\n4. Average rating by visitor segment:")

average_rating_by_mode = (
    df.groupby("VisitModeLabel")["Rating"]
    .mean()
    .sort_values(ascending=False)
)

print(average_rating_by_mode.round(2).to_string())

plt.figure(figsize=(9, 6))

average_rating_by_mode.sort_values().plot(
    kind="barh"
)

plt.title("Average Rating by Visit Mode")
plt.xlabel("Average Rating")
plt.ylabel("Visit Mode")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "average_rating_by_visit_mode.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 7. Save analytical outputs
# --------------------------------------------------

attraction_popularity.head(10).to_csv(
    OUTPUT_DIR / "top_10_attractions.csv"
)

visit_mode_counts.to_csv(
    OUTPUT_DIR / "visit_mode_counts.csv"
)

rating_counts.to_csv(
    OUTPUT_DIR / "rating_distribution.csv"
)

average_rating_by_mode.to_csv(
    OUTPUT_DIR / "average_rating_by_visit_mode.csv"
)


print("\n" + "=" * 55)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 55)

print(f"Charts and analysis saved in: {OUTPUT_DIR}")
