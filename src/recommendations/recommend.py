
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRANSACTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
)

CATALOGUE_PATH = (
    PROJECT_ROOT
    / "data" / "raw"
    / "Additional_Data_for_Attraction_Sites"
    / "Updated_Item.xlsx"
)

TYPE_PATH = PROJECT_ROOT / "data" / "raw" / "Type.xlsx"


# --------------------------------------------------
# 2. TOURISM RECOMMENDER CLASS
# --------------------------------------------------

class TourismRecommender:

    def __init__(self):

        print("Loading tourism datasets...")

        self.transactions = pd.read_csv(TRANSACTIONS_PATH)
        self.catalogue = pd.read_excel(CATALOGUE_PATH)
        self.types = pd.read_excel(TYPE_PATH)

        self._prepare_data()
        self._create_broad_categories()
        self._build_content_model()

        print("Recommendation engine initialised successfully.")

    # --------------------------------------------------
    # 3. DATA PREPARATION
    # --------------------------------------------------

    def _prepare_data(self):

        self.transactions["AttractionId"] = (
            self.transactions["AttractionId"].astype(str)
        )

        self.catalogue["AttractionId"] = (
            self.catalogue["AttractionId"].astype(str)
        )

        self.transactions["Rating"] = pd.to_numeric(
            self.transactions["Rating"],
            errors="coerce"
        )

        # Map numeric attraction types using Type.xlsx.
        category_mapping = dict(
            zip(
                self.types["AttractionTypeId"].astype(str),
                self.types["AttractionType"]
            )
        )

        original_types = (
            self.catalogue["AttractionTypeId"].astype(str)
        )

        self.catalogue["AttractionCategory"] = (
            original_types
            .map(category_mapping)
            .fillna(original_types)
        )

        # Clean text columns.
        for column in [
            "Attraction",
            "AttractionCategory",
            "AttractionAddress"
        ]:

            self.catalogue[column] = (
                self.catalogue[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

        # Historical attraction statistics.
        self.popularity = (
            self.transactions
            .groupby("AttractionId")
            .agg(
                InteractionCount=("TransactionId", "count"),
                AverageRating=("Rating", "mean")
            )
            .reset_index()
        )

        self.global_rating = self.transactions["Rating"].mean()

        # Join attraction catalogue with transaction statistics.
        self.attraction_data = self.catalogue.merge(
            self.popularity,
            on="AttractionId",
            how="left"
        )

        self.attraction_data["InteractionCount"] = (
            self.attraction_data["InteractionCount"].fillna(0)
        )

        # Bayesian-smoothed rating.
        minimum_interactions = 100

        self.attraction_data["BayesianRating"] = (
            (
                self.attraction_data["InteractionCount"]
                * self.attraction_data["AverageRating"].fillna(
                    self.global_rating
                )
                + minimum_interactions * self.global_rating
            )
            /
            (
                self.attraction_data["InteractionCount"]
                + minimum_interactions
            )
        )

        # Popularity score.
        max_interactions = max(
            1,
            self.attraction_data["InteractionCount"].max()
        )

        self.attraction_data["PopularityScore"] = (
            self.attraction_data["BayesianRating"]
            *
            (
                np.log1p(
                    self.attraction_data["InteractionCount"]
                )
                /
                np.log1p(max_interactions)
            )
        )

    # --------------------------------------------------
    # 4. BROAD CATEGORY CREATION
    # --------------------------------------------------

    def _create_broad_categories(self):

        category_groups = {

            "Water & Coastal": [
                "Beach",
                "Beaches"
            ],

            "Religious & Heritage": [
                "Temple",
                "Religious Sites",
                "Ancient Ruins"
            ],

            "Museums & Heritage": [
                "Museum",
                "History Museums",
                "Historic Sites",
                "Speciality Museums"
            ],

            "Parks & Nature": [
                "Park",
                "National Parks",
                "Nature & Wildlife Areas"
            ],

            "Markets": [
                "Market",
                "Flea & Street Markets"
            ],

            "Water & Recreation": [
                "Water Parks",
                "Waterfalls",
                "Caverns & Caves"
            ]
        }

        category_lookup = {}

        for broad_category, detailed_categories in category_groups.items():

            for category in detailed_categories:

                category_lookup[category] = broad_category

        self.attraction_data["BroadCategory"] = (
            self.attraction_data["AttractionCategory"]
            .map(category_lookup)
            .fillna("Other / Individual Category")
        )

    # --------------------------------------------------
    # 5. CONTENT-BASED MODEL
    # --------------------------------------------------

    def _build_content_model(self):

        self.attraction_data["ContentText"] = (
            self.attraction_data["Attraction"]
            + " "
            + self.attraction_data["AttractionCategory"]
            + " "
            + self.attraction_data["BroadCategory"]
            + " "
            + self.attraction_data["AttractionAddress"]
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.content_matrix = self.vectorizer.fit_transform(
            self.attraction_data["ContentText"]
        )

        self.similarity_matrix = cosine_similarity(
            self.content_matrix
        )

        self.attraction_indices = {
            attraction_id: index
            for index, attraction_id
            in enumerate(self.attraction_data["AttractionId"])
        }

    # --------------------------------------------------
    # 6. POPULAR ATTRACTIONS
    # --------------------------------------------------

    def popular_attractions(self, top_n=10):

        results = self.attraction_data[
            self.attraction_data["InteractionCount"] > 0
        ].copy()

        results = results.sort_values(
            by="PopularityScore",
            ascending=False
        )

        return self._format_results(results, top_n)

    # --------------------------------------------------
    # 7. PERSONALISED RECOMMENDATIONS
    # --------------------------------------------------

    def recommend_for_user(self, user_id, top_n=10):

        history = self.transactions[
            self.transactions["UserId"].astype(str) == str(user_id)
        ].copy()

        if history.empty:

            return self.popular_attractions(top_n)

        visited_ids = set(history["AttractionId"])

        # Keep only attractions present in the catalogue.
        history = history[
            history["AttractionId"].isin(self.attraction_indices)
        ]

        if history.empty:

            return self.popular_attractions(top_n)

        history["Rating"] = history["Rating"].fillna(
            self.global_rating
        )

        # Give higher-rated experiences more weight.
        history["Weight"] = (
            history["Rating"].clip(lower=1, upper=5) / 5
        )

        weighted_scores = np.zeros(
            len(self.attraction_data)
        )

        total_weight = history["Weight"].sum()

        for _, row in history.iterrows():

            source_index = self.attraction_indices[
                row["AttractionId"]
            ]

            weighted_scores += (
                self.similarity_matrix[source_index]
                * row["Weight"]
            )

        if total_weight > 0:

            weighted_scores /= total_weight

        recommendations = self.attraction_data.copy()

        recommendations["ContentScore"] = weighted_scores

        # Normalise popularity.
        max_score = recommendations["PopularityScore"].max()

        if max_score > 0:

            recommendations["NormalisedPopularity"] = (
                recommendations["PopularityScore"] / max_score
            )

        else:

            recommendations["NormalisedPopularity"] = 0

        # Hybrid recommendation score.
        recommendations["RecommendationScore"] = (
            0.75 * recommendations["ContentScore"]
            + 0.25 * recommendations["NormalisedPopularity"]
        )

        # Exclude already visited attractions.
        recommendations = recommendations[
            ~recommendations["AttractionId"].isin(visited_ids)
        ]

        recommendations = recommendations.sort_values(
            by="RecommendationScore",
            ascending=False
        )

        return self._format_results(recommendations, top_n)

    # --------------------------------------------------
    # 8. DETAILED CATEGORY RECOMMENDATIONS
    # --------------------------------------------------

    def recommend_by_category(self, category, top_n=10):

        category = str(category).strip().lower()

        results = self.attraction_data[
            self.attraction_data["AttractionCategory"]
            .str.lower() == category
        ].copy()

        results = results.sort_values(
            by="PopularityScore",
            ascending=False
        )

        return self._format_results(results, top_n)

    # --------------------------------------------------
    # 9. BROAD CATEGORY RECOMMENDATIONS
    # --------------------------------------------------

    def recommend_by_broad_category(self, category, top_n=10):

        category = str(category).strip().lower()

        results = self.attraction_data[
            self.attraction_data["BroadCategory"]
            .str.lower() == category
        ].copy()

        results = results.sort_values(
            by="PopularityScore",
            ascending=False
        )

        return self._format_results(results, top_n)

    # --------------------------------------------------
    # 10. OUTPUT FORMATTING
    # --------------------------------------------------

    @staticmethod
    def _format_results(results, top_n):

        columns = [
            "AttractionId",
            "Attraction",
            "AttractionCategory",
            "BroadCategory",
            "InteractionCount",
            "AverageRating"
        ]

        extra_columns = [
            column
            for column in [
                "PopularityScore",
                "ContentScore",
                "RecommendationScore"
            ]
            if column in results.columns
        ]

        return (
            results[columns + extra_columns]
            .head(top_n)
            .reset_index(drop=True)
        )


# --------------------------------------------------
# 11. TESTING
# --------------------------------------------------

if __name__ == "__main__":

    recommender = TourismRecommender()

    print("\nDETAILED CATEGORY DISTRIBUTION")

    print(
        recommender.attraction_data[
            "AttractionCategory"
        ].value_counts().to_string()
    )

    print("\nBROAD CATEGORY DISTRIBUTION")

    print(
        recommender.attraction_data[
            "BroadCategory"
        ].value_counts().to_string()
    )

    print("\nTOP 10 POPULAR ATTRACTIONS")

    print(
        recommender.popular_attractions(10)
        .to_string(index=False)
    )

    sample_user = (
        recommender.transactions["UserId"].iloc[0]
    )

    print(
        f"\nPERSONALISED RECOMMENDATIONS: USER {sample_user}"
    )

    print(
        recommender.recommend_for_user(sample_user, 10)
        .to_string(index=False)
    )

    print("\nTOP 5 BEACH ATTRACTIONS")

    print(
        recommender.recommend_by_category(
            "Beaches", 5
        ).to_string(index=False)
    )

    print("\nTOP 5 PARKS & NATURE ATTRACTIONS")

    print(
        recommender.recommend_by_broad_category(
            "Parks & Nature", 5
        ).to_string(index=False)
    )
