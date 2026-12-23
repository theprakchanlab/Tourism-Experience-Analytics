
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load source files
# --------------------------------------------------

print("Loading source datasets...")

transactions = pd.read_excel(RAW_DIR / "Transaction.xlsx")
users = pd.read_excel(RAW_DIR / "User.xlsx")
cities = pd.read_excel(RAW_DIR / "City.xlsx")
countries = pd.read_excel(RAW_DIR / "Country.xlsx")
regions = pd.read_excel(RAW_DIR / "Region.xlsx")
continents = pd.read_excel(RAW_DIR / "Continent.xlsx")
modes = pd.read_excel(RAW_DIR / "Mode.xlsx")
types = pd.read_excel(RAW_DIR / "Type.xlsx")
attractions = pd.read_excel(
    RAW_DIR / "Additional_Data_for_Attraction_Sites" / "Updated_Item.xlsx"
)


# --------------------------------------------------
# 3. Enrich user geography
# --------------------------------------------------

print("Enriching visitor geography...")

users = users.merge(
    cities[["CityId", "CityName"]],
    on="CityId",
    how="left",
    validate="many_to_one"
)

users = users.merge(
    countries[["CountryId", "Country"]],
    on="CountryId",
    how="left",
    validate="many_to_one"
)

users = users.merge(
    regions[["RegionId", "Region"]],
    on="RegionId",
    how="left",
    validate="many_to_one"
)

users = users.merge(
    continents[["ContinentId", "Continent"]],
    on="ContinentId",
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# 4. Add visit-mode labels
# --------------------------------------------------

# --------------------------------------------------
# 4. Add visit-mode labels
# --------------------------------------------------

print("Mapping visit modes...")

# Keep the original Mode dataframe unchanged.
# Rename both columns in one operation.
mode_lookup = modes.rename(
    columns={
        "VisitModeId": "VisitMode",
        "VisitMode": "VisitModeLabel"
    }
)

# Join the readable visit-mode label to transactions.
transactions = transactions.merge(
    mode_lookup[["VisitMode", "VisitModeLabel"]],
    on="VisitMode",
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# 5. Add attraction category labels
# --------------------------------------------------

print("Preparing attraction categories...")

types["AttractionTypeId"] = types["AttractionTypeId"].astype(str)

type_lookup = dict(
    zip(types["AttractionTypeId"], types["AttractionType"])
)


def get_attraction_category(value):
    if pd.isna(value):
        return "Unknown"

    value_as_string = str(value).strip()

    if value_as_string in type_lookup:
        return type_lookup[value_as_string]

    # Some updated attraction records already contain
    # category names such as Museum, Temple, Beach, etc.
    return value_as_string


attractions["AttractionCategory"] = (
    attractions["AttractionTypeId"].apply(get_attraction_category)
)


# --------------------------------------------------
# 6. Add attraction location information
# --------------------------------------------------

print("Enriching attraction locations...")

attractions = attractions.merge(
    cities[["CityId", "CityName", "CountryId"]],
    left_on="AttractionCityId",
    right_on="CityId",
    how="left",
    validate="many_to_one"
)

attractions = attractions.rename(
    columns={
        "CityName": "AttractionCityName",
        "CountryId": "AttractionCountryId"
    }
)

attractions = attractions.merge(
    countries[["CountryId", "Country"]],
    left_on="AttractionCountryId",
    right_on="CountryId",
    how="left",
    validate="many_to_one"
)

attractions = attractions.rename(
    columns={"Country": "AttractionCountry"}
)


# Flag known location metadata that needs investigation.
attractions["PotentialGeographyInconsistency"] = (
    attractions["AttractionCityName"].eq("South Region")
    & attractions["AttractionAddress"]
        .fillna("")
        .str.contains("Malang", case=False)
)


# --------------------------------------------------
# 7. Integrate transactions and visitor information
# --------------------------------------------------

print("Joining transactions with visitors...")

master = transactions.merge(
    users,
    on="UserId",
    how="left",
    validate="many_to_one",
    indicator="UserJoinStatus"
)

unmatched_users = (master["UserJoinStatus"] == "left_only").sum()
master = master.drop(columns=["UserJoinStatus"])


# --------------------------------------------------
# 8. Integrate attraction information
# --------------------------------------------------

print("Joining attraction information...")

master = master.merge(
    attractions,
    on="AttractionId",
    how="left",
    validate="many_to_one",
    indicator="AttractionJoinStatus"
)

unmatched_attractions = (
    master["AttractionJoinStatus"] == "left_only"
).sum()

master = master.drop(columns=["AttractionJoinStatus"])


# --------------------------------------------------
# 9. Data quality checks
# --------------------------------------------------

print("\nRunning data quality checks...")

duplicate_transactions = master["TransactionId"].duplicated().sum()

report = [
    "TOURISM EXPERIENCE ANALYTICS - DATA QUALITY REPORT",
    "=" * 55,
    f"Source transaction rows: {len(transactions):,}",
    f"Master dataset rows: {len(master):,}",
    f"Master dataset columns: {len(master.columns):,}",
    f"Duplicate transaction IDs: {duplicate_transactions:,}",
    f"Unmatched visitor records: {unmatched_users:,}",
    f"Unmatched attraction records: {unmatched_attractions:,}",
    "",
    "Missing values by column:",
    master.isnull().sum().to_string(),
]

report_text = "\n".join(report)

print(report_text)


# --------------------------------------------------
# 10. Save processed dataset and report
# --------------------------------------------------

output_file = PROCESSED_DIR / "tourism_master.csv"
master.to_csv(output_file, index=False)

report_file = PROJECT_ROOT / "reports" / "data_quality_report.txt"
report_file.parent.mkdir(parents=True, exist_ok=True)
report_file.write_text(report_text, encoding="utf-8")

print("\nPreprocessing completed.")
print(f"Master dataset saved to: {output_file}")
print(f"Quality report saved to: {report_file}")
