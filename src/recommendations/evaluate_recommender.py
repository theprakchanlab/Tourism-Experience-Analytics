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

K_VALUES = [5, 10]


# ==================================================
# 2. EVALUATION METRICS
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
# 3. MAIN EVALUATION FUNCTION
# ==================================================

def main():

    print("\nInitialising recommendation engine...")

    recommender = TourismRecommender()

    transactions = recommender.transactions.copy()
    catalogue = recommender.attraction_data.copy()

    # Standardise IDs.
    transactions["UserId"] = (
        transactions["UserId"].astype(str)
    )

    transactions["AttractionId"] = (
        transactions["AttractionId"].astype(str)
    )

    catalogue["AttractionId"] = (
        catalogue["AttractionId"].astype(str)
    )

    # Ensure Rating is numeric.
    transactions["Rating"] = pd.to_numeric(
        transactions["Rating"],
        errors="coerce"
    )

    transactions = transactions.dropna(
        subset=["UserId", "AttractionId"]
    )

    print("Total transactions:", len(transactions))


    # ==================================================
    # 4. IDENTIFY ELIGIBLE VISITORS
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
    # 5. HOLD OUT ONE ATTRACTION PER VISITOR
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
    # 6. CREATE TRAINING DATA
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
    # 7. CALCULATE TRAINING-ONLY POPULARITY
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

    # Keep only attractions with transaction history.
    evaluation_catalogue = catalogue[
        catalogue["AttractionId"].isin(
            transactions["AttractionId"].unique()
        )
    ].copy()

    # IMPORTANT:
    # Remove popularity statistics calculated by the original
    # recommender using the complete dataset.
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

    # Merge statistics calculated exclusively from training data.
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

    # Bayesian-smoothed rating.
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

    # Logarithmic popularity score.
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
    # 8. PREPARE CONTENT SIMILARITY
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

    results = []


    # ==================================================
    # 9. EVALUATE THREE RECOMMENDATION METHODS
    # ==================================================

    print("\nStarting recommendation evaluation...")

    for count, (user_id, relevant_id) in enumerate(
        held_out.items(),
        start=1
    ):

        user_history = training[
            training["UserId"] == user_id
        ].copy()

        # Retain only attractions available in the content model.
        user_history = user_history[
            user_history["AttractionId"].isin(
                attraction_indices
            )
        ]

        visited_ids = set(
            user_history["AttractionId"]
        )

        # Exclude previously visited attractions.
        candidate_ids = [
            attraction_id
            for attraction_id in catalogue_ids
            if attraction_id not in visited_ids
        ]

        if relevant_id not in candidate_ids:
            continue

        # ----------------------------------------------
        # Rating-weighted content profile
        # ----------------------------------------------

        content_scores = np.zeros(
            len(recommender.attraction_data)
        )

        user_history["Rating"] = (
            user_history["Rating"].fillna(global_rating)
        )

        user_history["Weight"] = (
            user_history["Rating"].clip(1, 5) / 5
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

        # ----------------------------------------------
        # Method 1: Popularity-based
        # ----------------------------------------------

        popularity_ranked = sorted(
            candidate_ids,
            key=lambda attraction_id: (
                popularity_lookup.get(attraction_id, 0)
            ),
            reverse=True
        )

        # ----------------------------------------------
        # Method 2: Content-based
        # ----------------------------------------------

        content_ranked = sorted(
            candidate_ids,
            key=lambda attraction_id: (
                content_lookup.get(attraction_id, 0)
            ),
            reverse=True
        )

        # ----------------------------------------------
        # Method 3: Hybrid (75% content + 25% popularity)
        # ----------------------------------------------

        hybrid_ranked = sorted(
            candidate_ids,
            key=lambda attraction_id: (
                0.75 * content_lookup.get(
                    attraction_id, 0
                )
                + 0.25 * popularity_lookup.get(
                    attraction_id, 0
                )
            ),
            reverse=True
        )

        methods = {
            "Popularity": popularity_ranked,
            "Content-Based": content_ranked,
            "Hybrid": hybrid_ranked
        }

        # ----------------------------------------------
        # Calculate evaluation metrics
        # ----------------------------------------------

        for method_name, ranked_ids in methods.items():

            result = {
                "UserId": user_id,
                "HeldOutAttractionId": relevant_id,
                "Method": method_name
            }

            for k in K_VALUES:

                result.update(
                    calculate_metrics(
                        ranked_ids,
                        relevant_id,
                        k
                    )
                )

            results.append(result)

        if count % 500 == 0:

            print(
                f"Evaluated {count}/{len(held_out)} visitors..."
            )


    # ==================================================
    # 10. SAVE INDIVIDUAL RESULTS
    # ==================================================

    results_df = pd.DataFrame(results)

    if results_df.empty:

        raise RuntimeError(
            "No visitors could be evaluated. "
            "Check attraction IDs and catalogue coverage."
        )

    individual_path = (
        OUTPUT_DIR
        / "recommendation_evaluation_individual.csv"
    )

    results_df.to_csv(
        individual_path,
        index=False
    )


    # ==================================================
    # 11. CREATE SUMMARY REPORT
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

    visitor_counts = (
        results_df.groupby("Method")["UserId"]
        .nunique()
        .rename("EvaluatedVisitors")
        .reset_index()
    )

    summary = summary.merge(
        visitor_counts,
        on="Method"
    )

    summary_path = (
        OUTPUT_DIR
        / "recommendation_evaluation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )


    # ==================================================
    # 12. DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 65)
    print("RECOMMENDATION EVALUATION RESULTS")
    print("=" * 65)

    print("\nEligible visitors:", len(eligible_users))

    print(
        "Successfully evaluated visitors:",
        results_df["UserId"].nunique()
    )

    print("\nComparison:")

    print(
        summary.to_string(index=False)
    )

    print("\nSaved files:")

    print(individual_path)
    print(summary_path)

    print("\nEvaluation completed successfully.")


# ==================================================
# 13. RUN SCRIPT
# ==================================================

if __name__ == "__main__":
    main()