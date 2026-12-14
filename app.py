
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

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

# --------------------------------------------------
# HEADER
# --------------------------------------------------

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

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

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

# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------

st.sidebar.subheader("Upload Tourism Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = None

# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

if df is None:

    st.info("Please upload your tourism dataset to begin.")

    st.markdown("### Platform Modules")

    col1, col2, col3 = st.columns(3)

    col1.metric("Analytics", "EDA")
    col2.metric("Prediction", "Machine Learning")
    col3.metric("Personalization", "Recommendations")

    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("Business Intelligence Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Features", len(df.columns))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric(
        "Duplicate Records",
        int(df.duplicated().sum())
    )

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    st.write(df.describe(include="all").transpose())

# --------------------------------------------------
# DATA EXPLORER
# --------------------------------------------------

elif page == "Data Explorer":

    st.header("Tourism Data Explorer")

    st.write("Explore and filter tourism records.")

    selected_columns = st.multiselect(
        "Select columns",
        df.columns.tolist(),
        default=df.columns.tolist()
    )

    st.dataframe(
        df[selected_columns],
        use_container_width=True
    )

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False),
        file_name="tourism_data.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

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

        st.plotly_chart(fig, use_container_width=True)

        if len(numeric_columns) >= 2:

            st.subheader("Correlation Analysis")

            corr = df[numeric_columns].corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                title="Feature Correlation Heatmap",
                color_continuous_scale="RdBu_r"
            )

            st.plotly_chart(fig, use_container_width=True)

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

        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MACHINE LEARNING
# --------------------------------------------------

elif page == "Machine Learning":

    st.header("Machine Learning Studio")

    st.write(
        "Train classification or regression models "
        "using your tourism dataset."
    )

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if not numeric_columns:
        st.warning("Machine learning requires numerical features.")
        st.stop()

    target = st.selectbox(
        "Select target variable",
        numeric_columns
    )

    task = st.selectbox(
        "Select ML task",
        ["Classification", "Regression"]
    )

    if st.button("Train Machine Learning Model"):

        data = df.dropna(subset=[target]).copy()

        X = data.drop(columns=[target])
        y = data[target]

        if task == "Classification":
            if y.nunique() < 2:
                st.error("Target must contain at least two classes.")
                st.stop()

            if y.nunique() > 50:
                st.error(
                    "Too many unique target values for this "
                    "classification demo. Choose another target."
                )
                st.stop()

        # Encode categorical features
        X = pd.get_dummies(X, dummy_na=True)

        # Fill missing numeric values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())

        if X.empty or len(X) < 5:
            st.error("Insufficient usable data for training.")
            st.stop()

        if task == "Classification":

            encoder = LabelEncoder()
            y = encoder.fit_transform(y.astype(str))

            if len(np.unique(y)) < 2:
                st.error("At least two target classes are required.")
                st.stop()

            stratify = y if (
                np.min(np.bincount(y)) >= 2
            ) else None

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=stratify
            )

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)

            st.success("Classification model trained!")

            st.metric(
                "Model Accuracy",
                f"{accuracy * 100:.2f}%"
            )

        else:

            y = pd.to_numeric(y, errors="coerce")

            valid = y.notna()

            X = X.loc[valid]
            y = y.loc[valid]

            if len(X) < 5:
                st.error("Insufficient valid target values.")
                st.stop()

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            mae = mean_absolute_error(y_test, predictions)

            st.success("Regression model trained!")

            st.metric(
                "Mean Absolute Error",
                f"{mae:.3f}"
            )

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        }).sort_values(
            by="Importance",
            ascending=False
        ).head(15)

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top Feature Importance"
        )

        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# TOURISM RECOMMENDATIONS
# --------------------------------------------------

elif page == "Tourism Recommendations":

    st.header("Tourism Recommendation Engine")

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if not categorical_columns:

        st.warning(
            "No categorical columns available for recommendations."
        )

    else:

        selected_feature = st.selectbox(
            "Choose tourist preference",
            categorical_columns
        )

        preferences = (
            df[selected_feature]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if preferences:

            preference = st.selectbox(
                "Select preference",
                preferences
            )

            recommendations = df[
                df[selected_feature].astype(str) == preference
            ]

            st.subheader("Recommended Tourism Experiences")

            st.metric(
                "Matching Experiences",
                len(recommendations)
            )

            st.dataframe(
                recommendations.head(20),
                use_container_width=True
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Tourism Experience Analytics | "
    "Data Analytics • Machine Learning • Personalization"
)
