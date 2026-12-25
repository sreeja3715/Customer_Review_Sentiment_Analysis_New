
import streamlit as st
import pandas as pd
import os
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Customer Review Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Review Sentiment Analysis")
st.write(
    "Analyze customer reviews and predict "
    "Positive, Negative, or Neutral sentiment."
)

# ---------------- FILE PATHS ----------------

DATA_PATH = Path(
    "data/Womens Clothing E-Commerce Reviews (2).csv"
)

MODEL_PATH = Path("models/sentiment_pipeline.joblib")

# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None

    data = pd.read_csv(DATA_PATH)

    # Normalize column names
    data.columns = (
        data.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    return data


df = load_dataset()

if df is None:
    st.error(
        "Dataset not found. Please check the CSV file "
        "inside the data folder."
    )
    st.stop()

st.success("Dataset loaded successfully!")

# ---------------- PREPROCESSING ----------------

review_column = None

for col in [
    "review_text",
    "review",
    "text",
    "cleaned_review"
]:
    if col in df.columns:
        review_column = col
        break

if review_column is None:
    st.error("Review text column not found.")
    st.stop()

df = df.dropna(subset=[review_column]).copy()

df[review_column] = df[review_column].astype(str).str.strip()

df = df[df[review_column] != ""]

# ---------------- SENTIMENT LABELS ----------------

if "sentiment" in df.columns:
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()
    df = df[
        df["sentiment"].isin(
            ["Positive", "Negative", "Neutral"]
        )
    ]
    df["label"] = df["sentiment"]

elif "label" in df.columns:
    df["label"] = df["label"].astype(str).str.strip().str.title()
    df = df[
        df["label"].isin(
            ["Positive", "Negative", "Neutral"]
        )
    ]

elif "target" in df.columns:
    df["label"] = df["target"].astype(str).str.strip().str.title()
    df = df[
        df["label"].isin(
            ["Positive", "Negative", "Neutral"]
        )
    ]

elif "rating" in df.columns:
    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    df = df.dropna(subset=["rating"])

    df["label"] = df["rating"].apply(
        lambda x: (
            "Negative" if x <= 2
            else "Neutral" if x == 3
            else "Positive"
        )
    )

else:
    st.error(
        "Sentiment, label, target, or rating column not found."
    )
    st.stop()

df = df[
    df["label"].isin(
        ["Positive", "Negative", "Neutral"]
    )
]

if df["label"].nunique() < 2:
    st.error("At least two sentiment classes are required.")
    st.stop()

st.write("Total Valid Reviews:", len(df))

# ---------------- MODEL PATH ----------------

os.makedirs("models", exist_ok=True)

# Load previously saved model if available
if "model" not in st.session_state:
    st.session_state.model = None

if "model_metrics" not in st.session_state:
    st.session_state.model_metrics = None

if st.session_state.model is None and MODEL_PATH.exists():
    try:
        st.session_state.model = joblib.load(MODEL_PATH)
        st.success("Previously trained model loaded!")
    except Exception:
        st.warning(
            "Saved model could not be loaded. "
            "Please train the model again."
        )

# ---------------- TABS ----------------

tab1, tab2, tab3 = st.tabs(
    ["Train Model", "Predict Sentiment", "About"]
)

# ---------------- TRAIN MODEL ----------------

with tab1:

    st.header("Model Training")

    st.write("Dataset Preview")
    st.dataframe(df.head())

    st.write("Sentiment Distribution")
    st.bar_chart(df["label"].value_counts())

    if st.button("Train Model"):

        X = df[review_column]
        y = df["label"]

        with st.spinner("Training model..."):

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

            model = Pipeline([
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=10000,
                        ngram_range=(1, 2),
                        stop_words="english"
                    )
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced"
                    )
                )
            ])

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                y_test, predictions
            )

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=["Negative", "Neutral", "Positive"]
            )

            report = classification_report(
                y_test,
                predictions,
                labels=["Negative", "Neutral", "Positive"],
                output_dict=True,
                zero_division=0
            )

            joblib.dump(model, MODEL_PATH)

            st.session_state.model = model

            st.session_state.model_metrics = {
                "accuracy": accuracy,
                "confusion_matrix": cm,
                "report": report
            }

        st.success("Model trained and saved successfully!")

    # Display metrics
    if st.session_state.model_metrics is not None:

        metrics = st.session_state.model_metrics

        st.subheader("Model Performance")

        st.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        st.subheader("Confusion Matrix")

        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Negative", "Neutral", "Positive"],
            columns=["Negative", "Neutral", "Positive"]
        )

        st.dataframe(cm_df)

        st.subheader("Classification Report")

        report_df = pd.DataFrame(
            metrics["report"]
        ).transpose()

        st.dataframe(report_df.round(3))

# ---------------- PREDICT SENTIMENT ----------------

with tab2:

    st.header("Predict Customer Sentiment")

    if st.session_state.model is None:

        st.warning(
            "Please train the model first in the Train Model tab."
        )

    else:

        review = st.text_area(
            "Enter Customer Review",
            placeholder="Type your customer review here..."
        )

        if st.button("Predict Sentiment"):

            if review.strip():

                prediction = st.session_state.model.predict(
                    [review]
                )[0]

                probabilities = (
                    st.session_state.model.predict_proba(
                        [review]
                    )[0]
                )

                st.subheader("Prediction Result")

                if prediction == "Positive":
                    st.success("Positive Sentiment")

                elif prediction == "Negative":
                    st.error("Negative Sentiment")

                else:
                    st.info("Neutral Sentiment")

                probability_df = pd.DataFrame({
                    "Sentiment": st.session_state.model.classes_,
                    "Probability": probabilities
                })

                st.subheader("Prediction Probabilities")

                st.bar_chart(
                    probability_df.set_index("Sentiment")
                )

            else:
                st.warning("Please enter a review.")

# ---------------- ABOUT ----------------

with tab3:

    st.header("About This Project")

    st.write("""
    Customer Review Sentiment Analysis is a Machine Learning
    project that classifies customer reviews into three
    sentiment categories.

    **Algorithm:** Logistic Regression

    **Feature Extraction:** TF-IDF

    **Dataset:** Women's Clothing E-Commerce Reviews

    **Sentiment Classes:**
    - Positive
    - Negative
    - Neutral

    **Framework:** Streamlit
    """)
