# Customer Review Sentiment Analysis

A Streamlit application that trains a machine-learning model to classify customer reviews as **Positive**, **Neutral**, or **Negative**.

## Features
- Upload a CSV dataset from the Streamlit app.
- Detect common review-text and rating/sentiment column names.
- Convert ratings into labels: 1–2 = Negative, 3 = Neutral, 4–5 = Positive.
- TF-IDF text features with a Logistic Regression classifier.
- Test accuracy, classification report, and confusion matrix.
- Predict sentiment for a new review.

## 1. Dataset
Place your CSV at `data/reviews.csv` if using the command-line training script.

The app also lets you upload the CSV directly. It supports:
- Review text: `review_text`, `review`, `text`, or `cleaned_review`
- Label: `sentiment`, `label`, or `target`; OR
- Rating: `rating`, `score`, or `stars`

For the clothing reviews dataset, the `review_text` and `rating` columns are suitable.

## 2. Run locally on Windows
Open this folder in VS Code. In the VS Code terminal:

```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

A browser tab should open with the application.

## 3. Train from terminal (optional)
Copy your dataset to `data/reviews.csv`, then run:

```bash
python train.py --data data/reviews.csv
```

The trained model is saved to `models/sentiment_pipeline.joblib`.

## 4. Deploy with Streamlit Community Cloud
1. Create a GitHub repository and upload the project files.
2. Keep `app.py` and `requirements.txt` in the repository root.
3. Open Streamlit Community Cloud and sign in with your GitHub account.
4. Choose **Create app**, select your repository, branch, and `app.py`.
5. Deploy.
6. Open the app URL and upload your CSV in the **Train model** tab.
## 5. Model Performance

- **Algorithm:** TF-IDF + Logistic Regression
- **Dataset:** Clothing Customer Reviews
- **Total Reviews:** 22,641
- **Sentiment Classes:** Positive, Neutral, Negative
- **Accuracy:** 78.98%

## Live Demo

[Open Streamlit App](https://customerreviewsentimentanalysisnew-h9cgpq473dz2xu77npdr3u.streamlit.app/)

## Important
- The ZIP contains the application code, not your private dataset or previously trained model.
- Upload the dataset inside the deployed app to train its model. On hosted services, local files may reset when the app restarts, so keep a copy of your dataset and trained model.
- Do not upload private or sensitive customer information to a public repository.
