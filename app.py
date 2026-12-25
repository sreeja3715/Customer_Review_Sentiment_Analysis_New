
import os
import joblib
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Page settings
st.set_page_config(
    page_title="Customer Review Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Customer Review Sentiment Analysis")
st.write(
    "Train a sentiment model from your review dataset, "
    "then classify new customer reviews."
)

MODEL_PATH = "models/sentiment_pipeline.joblib"
os.makedirs("models", exist_ok=True)


def sentiment_from_rating(rating):
    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return None

    if rating <= 2:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    elif rating >= 4:
        return "Positive"

    return None


tab_train, tab_predict, tab_about = st.tabs(
    ["Train model", "Predict sentiment", "About"]
)

# ---------------- TRAIN MODEL ----------------

with tab_train:
    st.subheader("1. Upload your review dataset")

    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)

            st.write("### Dataset preview")
            st.dataframe(df.head(8), use_container_width=True)

            # Normalize column names
            df.columns = [
                str(c).strip().lower().replace(" ", "_")
                for c in df.columns
            ]

            # Find review column
            review_col = next(
                (
                    c for c in [
                        "review_text",
                        "review",
                        "text",
                        "cleaned_review"
                    ]
                    if c in df.columns
                ),
                None
            )

            # Find rating or sentiment column
            rating_col = next(
                (
                    c for c in ["rating", "score", "stars"]
                    if c in df.columns
                ),
                None
            )

            sentiment_col = next(
                (
                    c for c in ["sentiment", "label", "target"]
                    if c in df.columns
                ),
                None
            )

            if review_col is None:
                st.error(
                    "Review column not found. "
                    "Expected Review Text, review_text, "
                    "review or cleaned_review."
                )

            elif sentiment_col is None and rating_col is None:
                st.error(
                    "Dataset must contain either a rating "
                    "column or a sentiment column."
                )

            else:
                work = pd.DataFrame()
                work["review_text"] = df[review_col].fillna("").astype(str)

                if sentiment_col is not None:
                    work["sentiment"] = (
                        df[sentiment_col]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                        .str.title()
                    )
                else:
                    work["sentiment"] = df[rating_col].apply(
                        sentiment_from_rating
                    )

                work = work[
                    (work["review_text"].str.strip() != "")
                    & work["sentiment"].isin(
                        ["Positive", "Neutral", "Negative"]
                    )
                ]

                st.success(
                    f"Dataset loaded successfully! "
                    f"Valid reviews: {len(work)}"
                )

                st.write("### Sentiment distribution")
                st.bar_chart(work["sentiment"].value_counts())

                if st.button("Train Model"):
                    if len(work) < 10:
                        st.error(
                            "At least 10 valid reviews are needed."
                        )
                    elif work["sentiment"].nunique() < 2:
                        st.error(
                            "At least two sentiment classes are needed."
                        )
                    else:
                        X = work["review_text"]
                        y = work["sentiment"]

                        class_counts = y.value_counts()
                        stratify_value = (
                            y if class_counts.min() >= 2 else None
                        )

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=0.2,
                            random_state=42,
                            stratify=stratify_value
                        )

                        model = Pipeline([
                            (
                                "tfidf",
                                TfidfVectorizer(
                                    max_features=30000,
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

                        with st.spinner("Training model..."):
                            model.fit(X_train, y_train)

                        predictions = model.predict(X_test)
                        accuracy = accuracy_score(y_test, predictions)

                        joblib.dump(model, MODEL_PATH)

                        st.success("Model trained and saved successfully!")

                        st.metric(
                            "Model Accuracy",
                            f"{accuracy * 100:.2f}%"
                        )

                        st.write("### Classification Report")
                        st.text(
                            classification_report(
                                y_test,
                                predictions,
                                zero_division=0
                            )
                        )

                        st.write("### Confusion Matrix")
                        labels = sorted(work["sentiment"].unique())
                        cm = confusion_matrix(
                            y_test,
                            predictions,
                            labels=labels
                        )
                        st.write(
                            pd.DataFrame(
                                cm,
                                index=labels,
                                columns=labels
                            )
                        )

        except Exception as e:
            st.error(f"Error: {e}")


# ---------------- PREDICT SENTIMENT ----------------

with tab_predict:
    st.subheader("Predict customer review sentiment")

    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)

            review = st.text_area(
                "Enter a customer review",
                placeholder="Type your review here..."
            )

            if st.button("Predict Sentiment"):
                if review.strip():
                    prediction = model.predict([review])[0]

                    st.success(
                        f"Predicted Sentiment: {prediction}"
                    )
                else:
                    st.warning("Please enter a review.")

        except Exception as e:
            st.error(f"Could not load model: {e}")
    else:
        st.info(
            "Please train the model first using the Train model tab."
        )


# ---------------- ABOUT ----------------

with tab_about:
    st.subheader("About this project")

    st.write("""
    This project analyzes customer reviews and classifies
    them into three sentiment categories:

    - Positive
    - Neutral
    - Negative

    Machine Learning Algorithm: Logistic Regression

    Text Feature Extraction: TF-IDF

    Framework: Streamlit
    """)
