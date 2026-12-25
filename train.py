"""Train the sentiment model from a CSV dataset.

Usage:
    python train.py --data data/reviews.csv

Expected columns:
    review_text (or review/text/cleaned_review) and rating (1-5),
    OR review_text and sentiment (Positive/Neutral/Negative).
"""
import argparse
import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def rating_to_sentiment(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value <= 2: return "Negative"
    if value == 3: return "Neutral"
    if value >= 4: return "Positive"
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/reviews.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    cols = {c.lower().strip(): c for c in df.columns}
    review_col = next((cols[c] for c in ["review_text", "review", "text", "cleaned_review"] if c in cols), None)
    rating_col = next((cols[c] for c in ["rating", "score", "stars"] if c in cols), None)
    sentiment_col = next((cols[c] for c in ["sentiment", "label", "target"] if c in cols), None)
    if not review_col:
        raise ValueError("No review text column found.")
    data = pd.DataFrame({"review_text": df[review_col].fillna("").astype(str).str.strip()})
    if sentiment_col:
        data["sentiment"] = df[sentiment_col].astype(str).str.strip().str.title()
    elif rating_col:
        data["sentiment"] = df[rating_col].apply(rating_to_sentiment)
    else:
        raise ValueError("Dataset needs a sentiment/label column or rating column.")
    data = data.dropna()
    data = data[(data.review_text != "") & data.sentiment.isin(["Positive", "Neutral", "Negative"])]
    if len(data) < 30 or data.sentiment.nunique() < 2:
        raise ValueError("Need at least 30 usable reviews and at least 2 classes.")
    X_train, X_test, y_train, y_test = train_test_split(
        data.review_text, data.sentiment, test_size=0.2, random_state=42, stratify=data.sentiment
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/sentiment_pipeline.joblib")
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, zero_division=0))
    print("Saved: models/sentiment_pipeline.joblib")

if __name__ == "__main__":
    main()
