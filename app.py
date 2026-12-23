
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

from src.recommendations.recommend import TourismRecommender


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "tourism_master.csv"
)


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. HEADER
# ==================================================

st.title("🌍 Tourism Experience Analytics")

st.subheader(
    "Classification, Prediction and Recommendation System"
)

st.markdown("""
An interactive analytics platform designed to understand
tourist behaviour, predict visitor satisfaction and
generate personalized tourism recommendations.
""")

st.divider()


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Data Explorer",
        "Exploratory Data Analysis",
        "Machine Learning",
        "Tourism Recommendations"
    ]
)


# ==================================================
# 6. DATA UPLOAD AND AUTOMATIC DATASET LOADING
# ==================================================

st.sidebar.subheader("Tourism Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload another CSV file (optional)",
    type=["csv"]
)

try:

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.sidebar.success("Uploaded dataset loaded.")

    elif DEFAULT_DATA_PATH.exists():

        df = pd.read_csv(DEFAULT_DATA_PATH)

        st.sidebar.success(
            "Project dataset loaded automatically."
        )

    else:

        df = None

        st.sidebar.error(
            "Default tourism dataset not found."
        )

except Exception as error:

    df = None

    st.error(f"Error loading dataset: {error}")

    st.stop()


# ==================================================
# 7. DATA VALIDATION
# ==================================================

if df is None:

    st.warning(
        "Please upload a tourism CSV dataset or check "
        "the default dataset location."
    )

    st.markdown("### Platform Modules")

    col1, col2, col3 = st.columns(3)

    col1.metric("Analytics", "EDA")
    col2.metric("Prediction", "Machine Learning")
    col3.metric("Personalization", "Recommendations")

    st.stop()


if df.empty:

    st.error("The dataset is empty.")

    st.stop()


# ==================================================
# 8. HELPER FUNCTIONS
# ==================================================

@st.cache_resource
def load_recommender():

    return TourismRecommender()


def make_arrow_compatible(data):

    result = data.copy()

    for column in result.columns:

        if result[column].dtype == "object":

            result[column] = result[column].astype("string")

    return result


def prepare_features(data, target):

    X = data.drop(columns=[target]).copy()

    # Prevent direct target leakage.

    target_aliases = {
        "VisitMode": "VisitModeLabel",
        "VisitModeLabel": "VisitMode"
    }

    leakage_column = target_aliases.get(target)

    if leakage_column and leakage_column in X.columns:

        X = X.drop(columns=[leakage_column])

    # Remove identifier columns.

    identifier_columns = [
        "TransactionId",
        "UserId",
        "AttractionId"
    ]

    X = X.drop(
        columns=[
            col for col in identifier_columns
            if col in X.columns
        ]
    )

    # Select numerical features.

    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    # Select manageable categorical features.

    categorical_features = []

    for column in X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns:

        unique_count = X[column].nunique(dropna=True)

        if 1 < unique_count <= 50:

            categorical_features.append(column)

    selected_features = (
        numeric_features + categorical_features
    )

    X = X[selected_features].copy()

    # One-hot encoding.

    X = pd.get_dummies(
        X,
        columns=categorical_features,
        dummy_na=True,
        dtype=int
    )

    # Handle infinite and missing values.

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(
        X.median(numeric_only=True)
    ).fillna(0)

    return X


# ==================================================
# 9. BUSINESS INTELLIGENCE DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Business Intelligence Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Features",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    col4.metric(
        "Duplicate Records",
        int(df.duplicated().sum())
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        make_arrow_compatible(df.head(10)),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Dataset Information")

    st.dataframe(
        make_arrow_compatible(
            df.describe(include="all").transpose()
        ),
        use_container_width=True
    )


# ==================================================
# 10. DATA EXPLORER
# ==================================================

elif page == "Data Explorer":

    st.header("Tourism Data Explorer")

    st.write(
        "Explore and filter tourism records."
    )

    selected_columns = st.multiselect(
        "Select columns",
        df.columns.tolist(),
        default=df.columns.tolist()
    )

    if selected_columns:

        filtered_data = df[selected_columns]

        st.dataframe(
            make_arrow_compatible(filtered_data),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Dataset",
            filtered_data.to_csv(index=False),
            file_name="tourism_data.csv",
            mime="text/csv"
        )

    else:

        st.info("Select at least one column.")


# ==================================================
# 11. EXPLORATORY DATA ANALYSIS
# ==================================================

elif page == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if numeric_columns:

        selected_numeric = st.selectbox(
            "Select numerical feature",
            numeric_columns
        )

        fig = px.histogram(
            df,
            x=selected_numeric,
            title=f"Distribution of {selected_numeric}",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if len(numeric_columns) >= 2:

            st.subheader("Correlation Analysis")

            corr = df[numeric_columns].corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                title="Feature Correlation Heatmap",
                color_continuous_scale="RdBu_r"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.info("No numerical columns available.")

    if categorical_columns:

        selected_category = st.selectbox(
            "Select categorical feature",
            categorical_columns
        )

        category_counts = (
            df[selected_category]
            .astype(str)
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            selected_category,
            "Count"
        ]

        fig = px.bar(
            category_counts.head(15),
            x=selected_category,
            y="Count",
            title=f"Distribution of {selected_category}",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("No categorical columns available.")


# ==================================================
# 12. MACHINE LEARNING STUDIO
# ==================================================

elif page == "Machine Learning":

    st.header("Machine Learning Studio")

    st.write(
        "Train classification or regression models "
        "using your tourism dataset."
    )

    st.info(
        "High-cardinality text fields and identifier "
        "columns are excluded to improve training speed."
    )

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    task = st.selectbox(
        "Select ML task",
        ["Classification", "Regression"]
    )

    if task == "Classification":

        target_columns = df.columns.tolist()

    else:

        target_columns = numeric_columns

    if not target_columns:

        st.warning(
            "No suitable target columns available."
        )

        st.stop()

    default_target = (
        target_columns.index("VisitMode")
        if task == "Classification"
        and "VisitMode" in target_columns
        else 0
    )

    target = st.selectbox(
        "Select target variable",
        target_columns,
        index=default_target
    )

    if st.button(
        "Train Machine Learning Model",
        type="primary"
    ):

        with st.spinner(
            "Preparing data and training the model..."
        ):

            try:

                data = df.dropna(
                    subset=[target]
                ).copy()

                y = data[target]

                X = prepare_features(
                    data,
                    target
                )

                if X.empty:

                    st.error(
                        "No usable features available for training."
                    )

                    st.stop()

                if len(X) < 5:

                    st.error(
                        "Insufficient usable data for training."
                    )

                    st.stop()

                # ----------------------------------
                # CLASSIFICATION
                # ----------------------------------

                if task == "Classification":

                    if y.nunique() < 2:

                        st.error(
                            "Target must contain at least two classes."
                        )

                        st.stop()

                    if y.nunique() > 50:

                        st.error(
                            "Too many unique target values."
                        )

                        st.stop()

                    encoder = LabelEncoder()

                    y = encoder.fit_transform(
                        y.astype(str)
                    )

                    class_counts = np.bincount(y)

                    stratify = (
                        y
                        if np.min(class_counts) >= 2
                        and len(class_counts) <= int(len(y) * 0.2)
                        else None
                    )

                    X_train, X_test, y_train, y_test = (
                        train_test_split(
                            X,
                            y,
                            test_size=0.2,
                            random_state=42,
                            stratify=stratify
                        )
                    )

                    model = RandomForestClassifier(
                        n_estimators=50,
                        max_depth=18,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        random_state=42,
                        n_jobs=-1
                    )

                    model.fit(
                        X_train,
                        y_train
                    )

                    predictions = model.predict(X_test)

                    accuracy = accuracy_score(
                        y_test,
                        predictions
                    )

                    st.success(
                        "Classification model trained successfully!"
                    )

                    st.metric(
                        "Model Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                    st.write(
                        f"Training records: {len(X_train):,}"
                    )

                    st.write(
                        f"Testing records: {len(X_test):,}"
                    )

                    st.write(
                        f"Number of classes: {len(encoder.classes_)}"
                    )

                    st.write(
                        "Class labels:",
                        list(encoder.classes_)
                    )

                # ----------------------------------
                # REGRESSION
                # ----------------------------------

                else:

                    y = pd.to_numeric(
                        y,
                        errors="coerce"
                    )

                    valid = y.notna()

                    X = X.loc[valid]

                    y = y.loc[valid]

                    if len(X) < 5:

                        st.error(
                            "Insufficient numeric target records."
                        )

                        st.stop()

                    X_train, X_test, y_train, y_test = (
                        train_test_split(
                            X,
                            y,
                            test_size=0.2,
                            random_state=42
                        )
                    )

                    model = RandomForestRegressor(
                        n_estimators=50,
                        max_depth=18,
                        min_samples_leaf=2,
                        max_features=1.0,
                        random_state=42,
                        n_jobs=-1
                    )

                    model.fit(
                        X_train,
                        y_train
                    )

                    predictions = model.predict(X_test)

                    # Random Forest MAE.

                    mae = mean_absolute_error(
                        y_test,
                        predictions
                    )

                    # Baseline: predict the training mean.

                    baseline_predictions = np.full(
                        len(y_test),
                        y_train.mean()
                    )

                    baseline_mae = mean_absolute_error(
                        y_test,
                        baseline_predictions
                    )

                    st.success(
                        "Regression model trained successfully!"
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Random Forest MAE",
                        f"{mae:.3f}"
                    )

                    col2.metric(
                        "Baseline MAE",
                        f"{baseline_mae:.3f}"
                    )

                    improvement = (
                        (baseline_mae - mae) / baseline_mae * 100
                        if baseline_mae > 0
                        else 0
                    )

                    if mae < baseline_mae:

                        st.success(
                            f"Random Forest outperforms the baseline "
                            f"by {improvement:.2f}%."
                        )

                    elif mae == baseline_mae:

                        st.info(
                            "Random Forest and baseline have equal MAE."
                        )

                    else:

                        st.warning(
                            "Random Forest does not outperform "
                            "the baseline."
                        )

                    st.write(
                        f"Training records: {len(X_train):,}"
                    )

                    st.write(
                        f"Testing records: {len(X_test):,}"
                    )

                # ----------------------------------
                # FEATURE IMPORTANCE
                # ----------------------------------

                importance = pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": model.feature_importances_
                }).sort_values(
                    by="Importance",
                    ascending=False
                ).head(15)

                st.subheader("Top Feature Importance")

                fig = px.bar(
                    importance.sort_values(
                        by="Importance",
                        ascending=True
                    ),
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top 15 Important Features"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            except Exception as error:

                st.error(
                    f"Model training failed: {error}"
                )


# ==================================================
# 13. TOURISM RECOMMENDATIONS
# ==================================================

elif page == "Tourism Recommendations":

    st.header("Tourism Recommendation Engine")

    st.write(
        "Discover popular attractions and personalised "
        "tourism experiences."
    )

    try:

        recommender = load_recommender()

    except Exception as error:

        st.error(
            f"Could not initialise recommendation engine: {error}"
        )

        st.stop()

    recommendation_type = st.selectbox(
        "Choose Recommendation Type",
        [
            "Popular Attractions",
            "Personalised Recommendations",
            "Detailed Category Recommendations",
            "Broad Category Recommendations"
        ]
    )

    top_n = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10
    )

    recommendations = None

    # Popular attractions.

    if recommendation_type == "Popular Attractions":

        recommendations = recommender.popular_attractions(
            top_n=top_n
        )

    # Personalised recommendations.

    elif recommendation_type == "Personalised Recommendations":

        user_id = st.text_input(
            "Enter User ID",
            placeholder="Enter a valid tourism dataset User ID"
        )

        if user_id.strip():

            recommendations = recommender.recommend_for_user(
                user_id=user_id.strip(),
                top_n=top_n
            )

        else:

            st.info(
                "Enter a User ID to generate personalised recommendations."
            )

    # Detailed category recommendations.

    elif recommendation_type == "Detailed Category Recommendations":

        categories = sorted(
            recommender.attraction_data[
                "AttractionCategory"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if categories:

            category = st.selectbox(
                "Select Attraction Category",
                categories
            )

            recommendations = recommender.recommend_by_category(
                category=category,
                top_n=top_n
            )

        else:

            st.warning(
                "No attraction categories available."
            )

    # Broad category recommendations.

    elif recommendation_type == "Broad Category Recommendations":

        categories = sorted(
            recommender.attraction_data[
                "BroadCategory"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if categories:

            category = st.selectbox(
                "Select Broad Category",
                categories
            )

            recommendations = recommender.recommend_by_broad_category(
                category=category,
                top_n=top_n
            )

        else:

            st.warning(
                "No broad categories available."
            )

    # Display recommendations.

    if recommendations is not None:

        st.subheader(
            "Recommended Tourism Experiences"
        )

        st.metric(
            "Recommended Attractions",
            len(recommendations)
        )

        if recommendations.empty:

            st.info(
                "No matching attractions found."
            )

        else:

            display_recommendations = make_arrow_compatible(
                recommendations
            )

            st.dataframe(
                display_recommendations,
                use_container_width=True,
                hide_index=True
            )

            csv_data = recommendations.to_csv(
                index=False
            )

            st.download_button(
                "Download Recommendations",
                csv_data,
                file_name="tourism_recommendations.csv",
                mime="text/csv"
            )


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.caption(
    "Tourism Experience Analytics | "
    "Data Analytics • Machine Learning • Personalization"
)
