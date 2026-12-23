# 🌍 Tourism Experience Analytics

### Classification, Prediction and Recommendation System

An end-to-end tourism analytics project that explores visitor behaviour, analyses tourism trends, predicts visitor preferences, and generates attraction recommendations using data analytics and machine learning.

## 📌 Project Overview

Tourism Experience Analytics aims to derive actionable insights from tourism transaction and visitor data.

The project combines exploratory data analysis, machine learning, temporal analysis, and recommendation techniques in an interactive Streamlit application.

## 🎯 Project Objectives

- Analyse tourism visitor behaviour and travel patterns.
- Explore visitor ratings and attraction preferences.
- Classify visitor travel modes.
- Predict visitor ratings using machine learning.
- Develop personalised tourism attraction recommendations.
- Evaluate recommendation quality and model robustness.

## 🚀 Application Features

### 1. Dashboard
An overview of tourism data and key analytical insights.

### 2. Data Explorer
Explore the underlying tourism dataset and its attributes.

### 3. Exploratory Data Analysis
Visualise visitor distributions, ratings, popular attractions, and travel modes.

### 4. Machine Learning
- Visit Mode Classification
- Visitor Rating Prediction
- Model evaluation and feature importance analysis

### 5. Tourism Recommendation System
- Popular attraction recommendations
- Personalised recommendations
- Category-based recommendations
- Hybrid recommendation experiments

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Interactive web application |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Plotly | Interactive visualisation |
| Scikit-learn | Machine learning |
| OpenPyXL | Excel data processing |

## 📂 Project Structure

```text
Tourism_Experience_Analytics/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│       └── tourism_master.csv
│
├── reports/
│   ├── eda/
│   └── models/
│
└── src/
    ├── data/
    │   ├── eda.py
    │   └── preprocess.py
    │
    ├── models/
    │   ├── classification_diagnostics.py
    │   ├── compare_rating_models.py
    │   ├── temporal_rating_experiment.py
    │   ├── temporal_user_history_validation.py
    │   ├── train_models.py
    │   └── visitor_rating_analysis.py
    │
    └── recommendations/
        ├── evaluate_recommender.py
        ├── optimise_hybrid.py
        ├── recommend.py
        └── test_robustness.py
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/theprakchanlab/Tourism-Experience-Analytics.git
cd Tourism-Experience-Analytics
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the dataset

The application expects its default processed dataset at:

```text
data/processed/tourism_master.csv
```

The Streamlit application also supports uploading a CSV dataset through its interface.

The preprocessing and recommendation modules require the relevant source Excel files, including visitor transactions, users, geographical information, attraction types, and attraction catalogue data.

**Dataset availability:** The original datasets are not included in this public repository. Obtain the required files separately and place them in the expected local directories before running modules that depend on them.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Analytical and Machine Learning Work

The project includes:

- Exploratory data analysis
- Data preprocessing and quality checks
- Visit mode classification
- Visitor rating prediction
- Temporal rating experiments
- User-history validation
- Recommendation evaluation
- Hybrid recommendation optimisation
- Recommendation robustness testing

Evaluation reports and visualisations are available in the `reports/` directory.

## 📈 Model Evaluation

The project evaluates classification, regression, and recommendation approaches using relevant performance metrics and validation experiments.

The evaluation outputs are maintained in:

```text
reports/models/
```

## 🌐 Deployment

The application can be deployed using Streamlit Community Cloud.

1. Connect your GitHub account.
2. Select this repository.
3. Choose `app.py` as the application entry point.
4. Configure the required Python dependencies.
5. Ensure the required dataset is securely and appropriately available to the deployed application.

The repository does not contain the original datasets. A successful deployment of the dashboard therefore requires an appropriate dataset-access strategy.

## 🔒 Data and Privacy

Tourism datasets are intentionally excluded from this public repository. Users should ensure they have permission to access and process any datasets they use.

## 👨‍💻 Author

**Prakash Chandra**

GitHub: https://github.com/theprakchanlab

---

*Tourism Experience Analytics — Turning tourism data into actionable insights.*