import os
import re
from collections import Counter
from pathlib import Path

import joblib


OVERALL_SENTIMENT_MODEL_PATH = Path("models/imdb_sentiment_model.joblib")
ASPECT_SENTIMENT_MODEL_PATH = Path("models/aspect_sentiment_model.joblib")

CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:"
    r"\.|,|;|!|\?"
    r"|\bbut\b"
    r"|\bhowever\b"
    r"|\balthough\b"
    r"|\bthough\b"
    r"|\bwhile\b"
    r"|\bwhereas\b"
    r"|\band\b"
    r")\s*",
    flags=re.IGNORECASE,
)



def load_joblib_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def get_reviews_from_user() -> list[str]:
    while True:
        try:
            total_reviews = int(input("How many reviews do you want to enter? ").strip())
            if total_reviews > 0:
                break
            print("Please enter a number greater than 0.")
        except ValueError:
            print("Please enter a valid number.")

    reviews = []
    for index in range(total_reviews):
        while True:
            review = input(f"Enter review {index + 1}: ").strip()
            if review:
                reviews.append(review)
                break
            print("Review cannot be empty.")

    return reviews


def predict_review_sentiments(reviews: list[str]) -> list[str]:
    model = load_joblib_model(OVERALL_SENTIMENT_MODEL_PATH)
    if model is None:
        raise FileNotFoundError(
            f"Could not find {OVERALL_SENTIMENT_MODEL_PATH}. "
            "Train the IMDB sentiment model first."
        )

    return list(model.predict(reviews))


def predict_overall_sentiment(sentiments: list[str]) -> str:
    sentiment_counts = Counter(sentiments)
    positive_count = sentiment_counts.get("positive", 0)
    negative_count = sentiment_counts.get("negative", 0)

    if positive_count > negative_count:
        return "positive"
    if negative_count > positive_count:
        return "negative"
    return "mixed"


def split_review_into_clauses(review: str) -> list[str]:
    clauses = CLAUSE_SPLIT_PATTERN.split(review)
    return [clause.strip() for clause in clauses if clause.strip()]


def predict_aspects_if_available(reviews: list[str]) -> list[dict]:
    saved = load_joblib_model(ASPECT_SENTIMENT_MODEL_PATH)
    if saved is None:
        return []

    aspect_model = saved["aspect_model"]
    sentiment_model = saved["sentiment_model"]

    clauses = []
    for review in reviews:
        for clause in split_review_into_clauses(review):
            clauses.append({"review": review, "clause": clause})

    if not clauses:
        return []

    clause_texts = [item["clause"] for item in clauses]
    aspects = aspect_model.predict(clause_texts)
    sentiments = sentiment_model.predict(clause_texts)

    return [
        {
            "review": item["review"],
            "clause": item["clause"],
            "aspect": aspect,
            "sentiment": sentiment,
        }
        for item, aspect, sentiment in zip(clauses, aspects, sentiments)
    ]


def build_summary_prompt(
    reviews: list[str],
    review_sentiments: list[str],
    overall_sentiment: str,
    aspect_predictions: list[dict],
) -> str:
    review_lines = "\n".join(
        f"{index + 1}. [{sentiment}] {review}"
        for index, (review, sentiment) in enumerate(zip(reviews, review_sentiments))
    )

    if aspect_predictions:
        aspect_lines = "\n".join(
            f"- {item['aspect']} is {item['sentiment']}: {item['clause']}"
            for item in aspect_predictions
        )
    else:
        aspect_lines = "No aspect predictions available."

    return f"""
You are summarizing movie reviews.

Overall predicted sentiment: {overall_sentiment}

Reviews:
{review_lines}

Aspect predictions:
{aspect_lines}

Write a brief summary in 3-5 sentences. Mention the main positive and negative themes.
Do not invent details that are not present in the reviews.
""".strip()


def summarize_with_gemini(prompt: str) -> str | None:

    api_key = "AIzaSyC7X10yUoUCSbCB76wn1dcfFUbjvEl4FuM"

    try:
        from google import genai
    except ImportError:
        print("Gemini package is not installed.")
        print("Run: pip install google-genai")
        return None

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt,
        )

        return response.text.strip()

    except Exception as error:
        print(f"Gemini summary failed: {error}")
        return None

def summarize_locally(
    reviews: list[str],
    review_sentiments: list[str],
    overall_sentiment: str,
    aspect_predictions: list[dict],
) -> str:
    counts = Counter(review_sentiments)
    summary = (
        f"The overall review sentiment is {overall_sentiment}. "
        f"Out of {len(reviews)} reviews, {counts.get('positive', 0)} are positive "
        f"and {counts.get('negative', 0)} are negative."
    )

    if aspect_predictions:
        aspect_counts = Counter(
            f"{item['aspect']}:{item['sentiment']}" for item in aspect_predictions
        )
        common_aspects = ", ".join(
            label.replace(":", " - ") for label, _ in aspect_counts.most_common(3)
        )
        summary += f" The most noticeable aspect patterns are: {common_aspects}."

    return summary


def create_summary(
    reviews: list[str],
    review_sentiments: list[str],
    overall_sentiment: str,
    aspect_predictions: list[dict],
) -> str:
    prompt = build_summary_prompt(
        reviews,
        review_sentiments,
        overall_sentiment,
        aspect_predictions,
    )

    summary = summarize_with_gemini(prompt)
    if summary:
        return summary

    return summarize_locally(reviews, review_sentiments, overall_sentiment, aspect_predictions)


def main() -> None:
    

    reviews = get_reviews_from_user()
    review_sentiments = predict_review_sentiments(reviews)
    overall_sentiment = predict_overall_sentiment(review_sentiments)
    aspect_predictions = predict_aspects_if_available(reviews)

    print("\nReview sentiment predictions:")
    for index, (review, sentiment) in enumerate(zip(reviews, review_sentiments), start=1):
        print(f"{index}. {sentiment}: {review}")

    print(f"\nOverall sentiment: {overall_sentiment}")

    if aspect_predictions:
        print("\nAspect predictions:")
        for item in aspect_predictions:
            print(f"- {item['aspect']} - {item['sentiment']}: {item['clause']}")

    summary = create_summary(
        reviews,
        review_sentiments,
        overall_sentiment,
        aspect_predictions,
    )

    print("\nBrief summary:")
    print(summary)


if __name__ == "__main__":
    main()
