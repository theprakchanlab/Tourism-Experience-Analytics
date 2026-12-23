from pathlib import Path

import numpy as np
import pandas as pd

from recommend import TourismRecommender


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "reports" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_UNIQUE_ATTRACTIONS = 3
RANDOM_STATE = 42
MIN_INTERACTIONS = 100

WEIGHT_COMBINATIONS = [
    (0.90, 0.10),
    (0.75, 0.25),
    (0.50, 0.50),
    (0.25, 0.75),
    (0.10, 0.90)
]

K_VALUES = [5, 10]


# ==================================================
# 2. METRICS
# ==================================================

def calculate_metrics(ranked_ids, relevant_id, k):

    top_k = ranked_ids[:k]

    hit = int(relevant_id in top_k)

    precision = hit / k
    recall = float(hit)

    if hit:
        rank = top_k.index(relevant_id) + 1
        average_precision = 1 / rank
    else:
        average_precision = 0.0

    return {
        f"Precision@{k}": precision,
        f"Recall@{k}": recall,
        f"MAP@{k}": average_precision
    }


# ==================================================
# 3. MAIN FUNCTION
# ==================================================

def main():

    print("\nInitialising recommendation engine...")

    recommender = TourismRecommender()

    transactions = recommender.transactions.copy()
    catalogue = recommender.attraction_data.copy()

    transactions["UserId"] = (
        transactions["UserId"].astype(str)
    )

    transactions["AttractionId"] = (
        transactions["AttractionId"].astype(str)
    )

    catalogue["AttractionId"] = (
        catalogue["AttractionId"].astype(str)
    )

    transactions["Rating"] = pd.to_numeric(
        transactions["Rating"],
        errors="coerce"
    )

    transactions = transactions.dropna(
        subset=["UserId", "AttractionId"]
    )

    print("Total transactions:", len(transactions))


    # ==================================================
    # 4. ELIGIBLE USERS
    # ==================================================

    user_counts = (
        transactions.groupby("UserId")["AttractionId"]
        .nunique()
    )

    eligible_users = user_counts[
        user_counts >= MIN_UNIQUE_ATTRACTIONS
    ].index.tolist()

    print("Eligible visitors:", len(eligible_users))


    # ==================================================
    # 5. REPRODUCE THE SAME HOLDOUT SPLIT
    # ==================================================

    rng = np.random.default_rng(RANDOM_STATE)

    held_out = {}

    for user_id in eligible_users:

        attractions = (
            transactions.loc[
                transactions["UserId"] == user_id,
                "AttractionId"
            ]
            .drop_duplicates()
            .to_numpy()
        )

        held_out[user_id] = str(
            rng.choice(attractions)
        )

    held_out_df = pd.DataFrame([
        {
            "UserId": user_id,
            "AttractionId": attraction_id
        }
        for user_id, attraction_id in held_out.items()
    ])

    print("Held-out pairs:", len(held_out_df))


    # ==================================================
    # 6. TRAINING DATA
    # ==================================================

    training = transactions.merge(
        held_out_df.assign(IsHeldOut=True),
        on=["UserId", "AttractionId"],
        how="left"
    )

    training = training[
        training["IsHeldOut"].isna()
    ].drop(columns=["IsHeldOut"])

    print("Training transactions:", len(training))


    # ==================================================
    # 7. TRAINING-ONLY POPULARITY
    # ==================================================

    global_rating = training["Rating"].mean()

    if pd.isna(global_rating):
        global_rating = 0.0

    training_stats = (
        training.groupby("AttractionId")
        .agg(
            InteractionCount=("TransactionId", "count"),
            AverageRating=("Rating", "mean")
        )
        .reset_index()
    )

    evaluation_catalogue = catalogue[
        catalogue["AttractionId"].isin(
            transactions["AttractionId"].unique()
        )
    ].copy()

    # Remove full-dataset statistics to prevent leakage.
    old_columns = [
        "InteractionCount",
        "AverageRating",
        "BayesianRating",
        "PopularityScore",
        "NormalisedPopularity"
    ]

    evaluation_catalogue = evaluation_catalogue.drop(
        columns=old_columns,
        errors="ignore"
    )

    evaluation_catalogue = evaluation_catalogue.merge(
        training_stats,
        on="AttractionId",
        how="left"
    )

    evaluation_catalogue["InteractionCount"] = (
        evaluation_catalogue["InteractionCount"].fillna(0)
    )

    evaluation_catalogue["AverageRating"] = (
        evaluation_catalogue["AverageRating"].fillna(
            global_rating
        )
    )

    evaluation_catalogue["BayesianRating"] = (
        (
            evaluation_catalogue["InteractionCount"]
            * evaluation_catalogue["AverageRating"]
            + MIN_INTERACTIONS * global_rating
        )
        /
        (
            evaluation_catalogue["InteractionCount"]
            + MIN_INTERACTIONS
        )
    )

    max_interactions = max(
        1,
        evaluation_catalogue["InteractionCount"].max()
    )

    evaluation_catalogue["PopularityScore"] = (
        evaluation_catalogue["BayesianRating"]
        * (
            np.log1p(
                evaluation_catalogue["InteractionCount"]
            )
            / np.log1p(max_interactions)
        )
    )

    max_popularity = (
        evaluation_catalogue["PopularityScore"].max()
    )

    if max_popularity > 0:

        evaluation_catalogue["NormalisedPopularity"] = (
            evaluation_catalogue["PopularityScore"]
            / max_popularity
        )

    else:

        evaluation_catalogue["NormalisedPopularity"] = 0.0


    # ==================================================
    # 8. LOOKUP TABLES
    # ==================================================

    similarity_matrix = recommender.similarity_matrix

    attraction_indices = recommender.attraction_indices

    catalogue_ids = evaluation_catalogue[
        "AttractionId"
    ].tolist()

    popularity_lookup = (
        evaluation_catalogue.set_index("AttractionId")[
            "NormalisedPopularity"
        ].to_dict()
    )


    # ==================================================
    # 9. PREPARE USER PROFILES
    # ==================================================

    print("\nPreparing visitor profiles...")

    user_profiles = []

    for count, (user_id, relevant_id) in enumerate(
        held_out.items(),
        start=1
    ):

        user_history = training[
            training["UserId"] == user_id
        ].copy()

        user_history = user_history[
            user_history["AttractionId"].isin(
                attraction_indices
            )
        ]

        visited_ids = set(
            user_history["AttractionId"]
        )

        candidate_ids = [
            attraction_id
            for attraction_id in catalogue_ids
            if attraction_id not in visited_ids
        ]

        if relevant_id not in candidate_ids:
            continue

        user_history["Rating"] = (
            user_history["Rating"].fillna(global_rating)
        )

        user_history["Weight"] = (
            user_history["Rating"].clip(1, 5) / 5
        )

        content_scores = np.zeros(
            len(recommender.attraction_data)
        )

        total_weight = user_history["Weight"].sum()

        for _, row in user_history.iterrows():

            source_index = attraction_indices[
                row["AttractionId"]
            ]

            content_scores += (
                similarity_matrix[source_index]
                * row["Weight"]
            )

        if total_weight > 0:
            content_scores /= total_weight

        content_lookup = {
            attraction_id: content_scores[index]
            for attraction_id, index
            in attraction_indices.items()
        }

        user_profiles.append({
            "UserId": user_id,
            "RelevantId": relevant_id,
            "Candidates": candidate_ids,
            "ContentScores": content_lookup
        })

        if count % 500 == 0:
            print(
                f"Prepared {count}/{len(held_out)} visitors..."
            )


    print("Usable visitor profiles:", len(user_profiles))


    # ==================================================
    # 10. EVALUATE POPULARITY BASELINE
    # ==================================================

    print("\nEvaluating popularity baseline...")

    popularity_results = []

    for profile in user_profiles:

        ranked_ids = sorted(
            profile["Candidates"],
            key=lambda attraction_id: (
                popularity_lookup.get(attraction_id, 0)
            ),
            reverse=True
        )

        row = {
            "UserId": profile["UserId"],
            "Method": "Popularity"
        }

        for k in K_VALUES:

            row.update(
                calculate_metrics(
                    ranked_ids,
                    profile["RelevantId"],
                    k
                )
            )

        popularity_results.append(row)


    # ==================================================
    # 11. TEST HYBRID WEIGHTS
    # ==================================================

    print("\nTesting hybrid weight combinations...")

    all_results = []

    for content_weight, popularity_weight in WEIGHT_COMBINATIONS:

        method_name = (
            f"Content_{int(content_weight * 100)}"
            f"_Popularity_{int(popularity_weight * 100)}"
        )

        print("\nTesting:", method_name)

        for profile in user_profiles:

            candidate_ids = profile["Candidates"]

            content_lookup = profile["ContentScores"]

            ranked_ids = sorted(
                candidate_ids,
                key=lambda attraction_id: (
                    content_weight
                    * content_lookup.get(attraction_id, 0)
                    +
                    popularity_weight
                    * popularity_lookup.get(attraction_id, 0)
                ),
                reverse=True
            )

            row = {
                "UserId": profile["UserId"],
                "Method": method_name,
                "ContentWeight": content_weight,
                "PopularityWeight": popularity_weight
            }

            for k in K_VALUES:

                row.update(
                    calculate_metrics(
                        ranked_ids,
                        profile["RelevantId"],
                        k
                    )
                )

            all_results.append(row)


    # ==================================================
    # 12. SAVE INDIVIDUAL RESULTS
    # ==================================================

    results_df = pd.DataFrame(all_results)

    individual_path = (
        OUTPUT_DIR / "hybrid_optimisation_individual.csv"
    )

    results_df.to_csv(
        individual_path,
        index=False
    )


    # ==================================================
    # 13. CREATE SUMMARY
    # ==================================================

    metric_columns = [
        "Precision@5",
        "Recall@5",
        "MAP@5",
        "Precision@10",
        "Recall@10",
        "MAP@10"
    ]

    summary = (
        results_df.groupby("Method")[metric_columns]
        .mean()
        .reset_index()
    )

    baseline_df = pd.DataFrame(popularity_results)

    baseline_summary = (
        baseline_df[metric_columns]
        .mean()
        .to_frame()
        .T
    )

    baseline_summary.insert(
        0,
        "Method",
        "Popularity"
    )

    summary = pd.concat(
        [baseline_summary, summary],
        ignore_index=True
    )

    summary = summary.drop_duplicates(
        subset=["Method"]
    )

    summary = summary.sort_values(
        "MAP@5",
        ascending=False
    ).reset_index(drop=True)

    summary["Rank"] = np.arange(1, len(summary) + 1)

    summary_path = (
        OUTPUT_DIR / "hybrid_optimisation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )


    # ==================================================
    # 14. DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 75)
    print("HYBRID WEIGHT OPTIMISATION RESULTS")
    print("=" * 75)

    print("\nVisitors evaluated:", len(user_profiles))

    print("\nResults ranked by MAP@5:")

    print(
        summary.to_string(index=False)
    )

    print("\nBest configuration:")

    print(summary.iloc[0].to_string())

    print("\nSaved files:")
    print(individual_path)
    print(summary_path)

    print("\nOptimisation completed successfully.")


# ==================================================
# 15. EXECUTE
# ==================================================

if __name__ == "__main__":
    main()