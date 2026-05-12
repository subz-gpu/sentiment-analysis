from flask import Flask, render_template, request, jsonify
import joblib
import re
from collections import Counter

from summarizer import create_summary

app = Flask(__name__)

# =========================
# LOAD MODELS
# =========================
sentiment_model = joblib.load("models/imdb_sentiment_model.joblib")

aspect_bundle = joblib.load("models/aspect_sentiment_model.joblib")
aspect_model = aspect_bundle["aspect_model"]
sentiment_model_aspect = aspect_bundle["sentiment_model"]

# =========================
# CLAUSE SPLITTER
# =========================
CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:\.|,|;|!|\?| and | but | however | although | though | while | whereas )\s*",
    flags=re.IGNORECASE,
)

def split_clauses(text: str):
    return [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(text) if c.strip()]


# =========================
# PREDICTION HELPERS
# =========================
def predict_sentiment(texts):
    return list(sentiment_model.predict(texts))


def predict_aspects(text: str):
    clauses = split_clauses(text)
    if not clauses:
        return []

    aspects = aspect_model.predict(clauses)
    sentiments = sentiment_model_aspect.predict(clauses)

    return [
        {"clause": c, "aspect": a, "sentiment": s}
        for c, a, s in zip(clauses, aspects, sentiments)
    ]


def get_overall_sentiment(sentiments):
    c = Counter(sentiments)

    pos = c.get("positive", 0)
    neg = c.get("negative", 0)

    if pos > neg:
        return "positive"
    elif neg > pos:
        return "negative"
    return "mixed"

def group_aspects(aspects):
    grouped = {}

    for item in aspects:
        aspect = item["aspect"]
        if aspect not in grouped:
            grouped[aspect] = {"positive": 0, "negative": 0, "neutral": 0}

        grouped[aspect][item["sentiment"]] += 1

    return grouped
# =========================
# ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# -------------------------
# SINGLE REVIEW
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    review = data.get("review", "")

    sentiment = predict_sentiment([review])[0]
    aspects = predict_aspects(review)

    grouped = group_aspects(aspects)
    return jsonify({
    "sentiment": sentiment,
    "aspects": aspects
})

# -------------------------
# BATCH REVIEWS
# -------------------------
@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    data = request.json
    reviews = data.get("reviews", [])

    if not reviews:
        return jsonify({"error": "No reviews provided"}), 400

    # sentiment prediction
    sentiments = predict_sentiment(reviews)

    # aspect prediction (flattened)
    aspect_data = []
    for review in reviews:
        aspect_data.extend(predict_aspects(review))

    # overall sentiment
    overall = get_overall_sentiment(sentiments)

    # summary (Gemini if available, fallback local)
    summary = create_summary(
        reviews,
        sentiments,
        overall,
        aspect_data
    )

    return jsonify({
        "reviews": reviews,
        "sentiments": sentiments,
        "overall_sentiment": overall,
        "aspects": aspect_data,
        "summary": summary
    })


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)