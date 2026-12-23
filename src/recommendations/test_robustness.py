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
MIN_INTERACTIONS = 100

RANDOM_SEEDS = [21, 42, 55, 77, 99]

K_VALUES = [5, 10]

HYBRID_CONTENT_WEIGHT = 0.25
HYBRID_POPULARITY_WEIGHT = 0.75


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
    # 5. PREPARE MODEL REFERENCES
    # ==================================================

    similarity_matrix = recommender.similarity_matrix

    attraction_indices = recommender.attraction_indices

    catalogue_ids = set(
        catalogue["AttractionId"]
    )

    catalogue_ids = catalogue_ids.intersection(
        transactions["AttractionId"].unique()
    )

    catalogue_ids = sorted(catalogue_ids)

    all_results = []


    # ==================================================
    # 6. RUN MULTIPLE RANDOM SEEDS
    # ==================================================

    for seed in RANDOM_SEEDS:

        print("\n" + "=" * 60)
        print("RUNNING RANDOM SEED:", seed)
        print("=" * 60)

        rng = np.random.default_rng(seed)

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


        # ==================================================
        # 7. TRAINING DATA
        # ==================================================

        training = transactions.merge(
            held_out_df.assign(IsHeldOut=True),
            on=["UserId", "AttractionId"],
            how="left"
        )

        training = training[
            training["IsHeldOut"].isna()
        ].drop(columns=["IsHeldOut"])

        global_rating = training["Rating"].mean()

        if pd.isna(global_rating):
            global_rating = 0.0


        # ==================================================
        # 8. TRAINING-ONLY POPULARITY
        # ==================================================

        training_stats = (
            training.groupby("AttractionId")
            .agg(
                InteractionCount=("TransactionId", "count"),
                AverageRating=("Rating", "mean")
            )
            .reset_index()
        )

        evaluation_catalogue = catalogue[
            catalogue["AttractionId"].isin(catalogue_ids)
        ].copy()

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

        popularity_lookup = (
            evaluation_catalogue.set_index("AttractionId")[
                "NormalisedPopularity"
            ].to_dict()
        )


        # ==================================================
        # 9. EVALUATE EACH VISITOR
        # ==================================================

        run_results = []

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

            # Build content profile.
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

            # Popularity ranking.
            popularity_ranked = sorted(
                candidate_ids,
                key=lambda attraction_id: (
                    popularity_lookup.get(attraction_id, 0)
                ),
                reverse=True
            )

            # Hybrid ranking.
            hybrid_ranked = sorted(
                candidate_ids,
                key=lambda attraction_id: (
                    HYBRID_CONTENT_WEIGHT
                    * content_lookup.get(attraction_id, 0)
                    +
                    HYBRID_POPULARITY_WEIGHT
                    * popularity_lookup.get(attraction_id, 0)
                ),
                reverse=True
            )

            methods = {
                "Popularity": popularity_ranked,
                "Hybrid_25_75": hybrid_ranked
            }

            for method_name, ranked_ids in methods.items():

                row_result = {
                    "Seed": seed,
                    "UserId": user_id,
                    "HeldOutAttractionId": relevant_id,
                    "Method": method_name
                }

                for k in K_VALUES:

                    row_result.update(
                        calculate_metrics(
                            ranked_ids,
                            relevant_id,
                            k
                        )
                    )

                run_results.append(row_result)

            if count % 1000 == 0:
                print(
                    f"Seed {seed}: "
                    f"evaluated {count}/{len(held_out)} visitors"
                )

        all_results.extend(run_results)

        run_df = pd.DataFrame(run_results)

        print("\nSeed", seed, "results:")

        print(
            run_df.groupby("Method")[
                ["MAP@5", "MAP@10", "Recall@5", "Recall@10"]
            ].mean().to_string()
        )


    # ==================================================
    # 10. SAVE INDIVIDUAL RESULTS
    # ==================================================

    results_df = pd.DataFrame(all_results)

    individual_path = (
        OUTPUT_DIR / "robustness_individual.csv"
    )

    results_df.to_csv(
        individual_path,
        index=False
    )


    # ==================================================
    # 11. SUMMARY BY METHOD AND SEED
    # ==================================================

    metric_columns = [
        "Precision@5",
        "Recall@5",
        "MAP@5",
        "Precision@10",
        "Recall@10",
        "MAP@10"
    ]

    seed_summary = (
        results_df.groupby(
            ["Seed", "Method"]
        )[metric_columns]
        .mean()
        .reset_index()
    )

    seed_summary_path = (
        OUTPUT_DIR / "robustness_seed_summary.csv"
    )

    seed_summary.to_csv(
        seed_summary_path,
        index=False
    )


    # ==================================================
    # 12. MEAN AND STANDARD DEVIATION
    # ==================================================

    summary = (
        seed_summary.groupby("Method")[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary_path = (
        OUTPUT_DIR / "robustness_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )


    # ==================================================
    # 13. DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 75)
    print("RECOMMENDATION ROBUSTNESS TEST RESULTS")
    print("=" * 75)

    print("\nRandom seeds:", RANDOM_SEEDS)

    print("\nAverage metrics and standard deviations:")

    print(
        summary.to_string(index=False)
    )

    print("\nSaved files:")
    print(individual_path)
    print(seed_summary_path)
    print(summary_path)

    print("\nRobustness testing completed successfully.")


# ==================================================
# 14. EXECUTE
# ==================================================

if __name__ == "__main__":
    main()