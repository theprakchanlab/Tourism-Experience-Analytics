
from pathlib import Path

import pandas as pd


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

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. Analyse visitor-level rating behaviour
# --------------------------------------------------

print("\nAnalysing visitor rating behaviour...")

visitor_stats = (
    df.groupby("UserId")
    .agg(
        transactions=("TransactionId", "count"),
        average_rating=("Rating", "mean"),
        rating_std=("Rating", "std"),
        visit_modes=("VisitModeLabel", "nunique"),
    )
    .reset_index()
)

# A visitor with only one rating has no measurable
# within-visitor rating variation.
visitor_stats["rating_std"] = (
    visitor_stats["rating_std"].fillna(0)
)


# --------------------------------------------------
# 4. Analyse one-time and repeat visitors
# --------------------------------------------------

one_time = visitor_stats[
    visitor_stats["transactions"] == 1
]

repeat = visitor_stats[
    visitor_stats["transactions"] > 1
]

print("\nVisitor statistics:")
print("Total visitors:", len(visitor_stats))
print("One-time visitors:", len(one_time))
print("Repeat visitors:", len(repeat))

print(
    "Repeat visitor percentage:",
    round(len(repeat) / len(visitor_stats) * 100, 2),
    "%"
)


# --------------------------------------------------
# 5. Compare average ratings
# --------------------------------------------------

print("\nAverage rating behaviour:")

print(
    "One-time visitors:",
    round(one_time["average_rating"].mean(), 3)
)

print(
    "Repeat visitors:",
    round(repeat["average_rating"].mean(), 3)
)

print(
    "Repeat visitor average rating variation:",
    round(repeat["rating_std"].mean(), 3)
)


# --------------------------------------------------
# 6. Analyse consistency
# --------------------------------------------------

print("\nVisitor rating consistency:")

consistent_visitors = (
    repeat["rating_std"] == 0
).sum()

print(
    "Repeat visitors with identical ratings:",
    consistent_visitors
)

print(
    "Repeat visitors with varying ratings:",
    len(repeat) - consistent_visitors
)


# --------------------------------------------------
# 7. Save visitor-level analysis
# --------------------------------------------------

visitor_stats.to_csv(
    OUTPUT_DIR / "visitor_rating_analysis.csv",
    index=False
)

print("\n" + "=" * 55)
print("VISITOR RATING ANALYSIS COMPLETED")
print("=" * 55)

print(
    "Output saved:",
    OUTPUT_DIR / "visitor_rating_analysis.csv"
)
