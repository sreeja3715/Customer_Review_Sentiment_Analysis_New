import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Customer Review Sentiment Analysis", page_icon="💬", layout="wide")
st.title("💬 Customer Review Sentiment Analysis")
st.write("Train a sentiment model from your review dataset, then classify new customer reviews.")

MODEL_PATH = "models/sentiment_pipeline.joblib"
os.makedirs("models", exist_ok=True)

def sentiment_from_rating(rating):
    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return None
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    if rating >= 4:
        return "Positive"
    return None

def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

tab_train, tab_predict, tab_about = st.tabs(["Train model", "Predict sentiment", "About"])

with tab_train:
    st.subheader("1. Upload your review dataset")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"], key="training_csv")
    st.caption("Your CSV should contain a review text column and either a rating column or a sentiment column.")
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.write("Dataset preview")
            st.dataframe(df.head(8), use_container_width=True)
            lower_to_original = {c.lower().strip(): c for c in df.columns}
            review_col = next((lower_to_original[c] for c in ["review_text", "review", "text", "cleaned_review"] if c in lower_to_original), None)
            rating_col = next((lower_to_original[c] for c in ["rating", "score", "stars"] if c in lower_to_original), None)
            sentiment_col = next((lower_to_original[c] for c in ["sentiment", "label", "target"] if c in lower_to_original), None)

            if review_col is None:
                st.error("Review text column not found. Rename it to review_text, review, text, or cleaned_review.")
            else:
                work = df[[review_col] + ([rating_col] if rating_col else []) + ([sentiment_col] if sentiment_col else [])].copy()
                work = work.rename(columns={review_col: "review_text"})
                if sentiment_col:
                    work["sentiment"] = work[sentiment_col].astype(str).str.strip().str.title()
                elif rating_col:
                    work["sentiment"] = work[rating_col].apply(sentiment_from_rating)
                else:
                    work["sentiment"] = None
                work["review_text"] = work["review_text"].fillna("").astype(str).str.strip()
                work = work.dropna(subset=["sentiment"])
                work = work[work["review_text"].str.len() > 0]
                work = work[work["sentiment"].isin(["Positive", "Neutral", "Negative"])]

                st.write(f"Usable rows: **{len(work):,}**")
                st.write(work["sentiment"].value_counts().rename_axis("Sentiment").to_frame("Count"))
                if len(work) < 30 or work["sentiment"].nunique() < 2:
                    st.warning("Please upload at least 30 usable reviews and at least 2 sentiment classes.")
                elif st.button("Train and save model", type="primary"):
                    with st.spinner("Training model..."):
                        X_train, X_test, y_train, y_test = train_test_split(
                            work["review_text"], work["sentiment"], test_size=0.2,
                            random_state=42, stratify=work["sentiment"]
                        )
                        model = build_pipeline()
                        model.fit(X_train, y_train)
                        predictions = model.predict(X_test)
                        joblib.dump(model, MODEL_PATH)
                    st.success("Model trained and saved successfully.")
                    st.metric("Test accuracy", f"{accuracy_score(y_test, predictions):.2%}")
                    st.text("Classification report")
                    st.code(classification_report(y_test, predictions, zero_division=0))
                    st.write("Confusion matrix")
                    labels = sorted(work["sentiment"].unique())
                    cm = confusion_matrix(y_test, predictions, labels=labels)
                    st.dataframe(pd.DataFrame(cm, index=labels, columns=labels), use_container_width=True)
        except Exception as e:
            st.error(f"Could not read or train from this file: {e}")

with tab_predict:
    st.subheader("2. Try a review")
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        review = st.text_area("Enter a customer review", placeholder="Example: The fabric is soft and the product is comfortable.")
        if st.button("Predict sentiment", type="primary"):
            if not review.strip():
                st.warning("Enter a review first.")
            else:
                prediction = model.predict([review.strip()])[0]
                probabilities = model.predict_proba([review.strip()])[0]
                classes = model.named_steps["classifier"].classes_
                st.success(f"Predicted sentiment: **{prediction}**")
                st.write("Model confidence")
                st.progress(float(max(probabilities)))
                st.caption(f"{max(probabilities):.1%}")
                st.dataframe(pd.DataFrame({"Sentiment": classes, "Probability": probabilities}).sort_values("Probability", ascending=False), use_container_width=True)
    else:
        st.info("No trained model found yet. Open the Train model tab, upload your CSV, and train the model first.")

with tab_about:
    st.markdown("""
    **Project:** Customer Review Sentiment Analysis

    **Workflow**
    1. Upload a CSV containing customer reviews.
    2. Create sentiment labels from a sentiment column, or from ratings (1–2 Negative, 3 Neutral, 4–5 Positive).
    3. Convert text into TF-IDF features.
    4. Train a Logistic Regression classifier.
    5. Evaluate the model and predict sentiment for new reviews.

    **Note:** This project trains from your uploaded dataset. It does not include a pretrained model or a real customer dataset.
    """)
