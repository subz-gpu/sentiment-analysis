from pathlib import Path
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATASET_PATH = Path(r"C:\Users\Subham\sentiment analysis\aspect_Sentiment_analysis_dataset.xlsx")
MODEL_PATH = Path("aspect_sentiment_model.joblib")

TEXT_COLUMN_CANDIDATES = ("review", "text")
ASPECT_COLUMN_CANDIDATES = ("aspect",)
SENTIMENT_COLUMN_CANDIDATES = ("aspect_sentiment", "sentiment")

GENERAL_TERMS = ["movie", "film", "experience", "overall", "it", "everything"]

SENTIMENT_PHRASES = {
    "positive": [
        "amazing",
        "excellent",
        "fantastic",
        "beautiful",
        "impressive",
        "brilliant",
        "nice",
        "good",
        "great",
        "enjoyable",
        "strong",
        "powerful",
        "unforgettable",
        "loved",
    ],
    "negative": [
        "boring",
        "bad",
        "terrible",
        "disappointing",
        "weak",
        "confusing",
        "poor",
        "awful",
        "dull",
        "flat",
        "predictable",
        "worst",
        "messy",
    ],
    "neutral": ["fine", "average", "okay", "decent", "adequate", "ordinary"],
    "mixed": [
        "a mixed bag",
        "good in parts",
        "hit and miss",
        "inconsistent",
        "uneven",
    ],
}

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


def build_text_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def first_existing_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    columns_by_lower_name = {str(column).lower().strip(): column for column in df.columns}
    for candidate in candidates:
        if candidate in columns_by_lower_name:
            return columns_by_lower_name[candidate]
    raise ValueError(
        f"Could not find any of these columns: {', '.join(candidates)}. "
        f"Available columns: {', '.join(map(str, df.columns))}"
    )


def load_dataset() -> pd.DataFrame:
    df = pd.read_excel(DATASET_PATH)

    text_column = first_existing_column(df, TEXT_COLUMN_CANDIDATES)
    aspect_column = first_existing_column(df, ASPECT_COLUMN_CANDIDATES)
    sentiment_column = first_existing_column(df, SENTIMENT_COLUMN_CANDIDATES)

    df = df[[text_column, aspect_column, sentiment_column]].copy()
    df.columns = ["text", "aspect", "sentiment"]

    df = df.dropna(subset=["text", "aspect", "sentiment"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["aspect"] = df["aspect"].astype(str).str.lower().str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[(df["text"] != "") & (df["aspect"] != "") & (df["sentiment"] != "")]

    return add_common_training_phrases(df)


def add_common_training_phrases(df: pd.DataFrame) -> pd.DataFrame:
    extra_rows = []
    aspect_terms = sorted(set(df["aspect"].tolist()) | {"general"})

    for aspect in aspect_terms:
        terms = GENERAL_TERMS if aspect == "general" else [aspect]
        for sentiment, phrases in SENTIMENT_PHRASES.items():
            for term in terms:
                for phrase in phrases:
                    extra_rows.append(
                        {
                            "text": f"The {term} was {phrase}.",
                            "aspect": aspect,
                            "sentiment": sentiment,
                        }
                    )

    extra_df = pd.DataFrame(extra_rows)
    return pd.concat([df, extra_df], ignore_index=True)


def split_review_into_clauses(review: str) -> list[str]:
    clauses = CLAUSE_SPLIT_PATTERN.split(str(review))
    return [clause.strip() for clause in clauses if clause.strip()]


def make_aspect_pattern(aspects: list[str]) -> re.Pattern:
    terms = set(aspects) - {"general"}

    for aspect in list(terms):
        terms.update(aspect.split())

    escaped_terms = sorted((re.escape(term) for term in terms if len(term) > 2), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped_terms) + r")\b", flags=re.IGNORECASE)


def has_explicit_aspect(clause: str, aspect_pattern: re.Pattern) -> bool:
    return bool(aspect_pattern.search(clause))


def predict_aspect_sentiment_clauses(review: str, model_path=MODEL_PATH):
    saved = joblib.load(model_path)
    aspect_model = saved["aspect_model"]
    sentiment_model = saved["sentiment_model"]
    aspect_pattern = saved["aspect_pattern"]

    clauses = split_review_into_clauses(review)
    if not clauses:
        return []

    aspects = aspect_model.predict(clauses)
    sentiments = sentiment_model.predict(clauses)

    predictions = []
    for clause, aspect, sentiment in zip(clauses, aspects, sentiments):
        if not has_explicit_aspect(clause, aspect_pattern):
            aspect = "general"
        predictions.append({"clause": clause, "aspect": aspect, "sentiment": sentiment})

    return predictions


def predict_aspect_sentiment(texts, model_path=MODEL_PATH):
    return [
        {
            "review": text,
            "predictions": predict_aspect_sentiment_clauses(text, model_path),
        }
        for text in texts
    ]


def stratify_labels(df: pd.DataFrame):
    combined = df["aspect"] + "|" + df["sentiment"]
    if combined.value_counts().min() >= 2:
        return combined
    return df["sentiment"]


def main() -> None:
    df = load_dataset()

    x_train, x_test, y_aspect_train, y_aspect_test, y_sentiment_train, y_sentiment_test = train_test_split(
        df["text"],
        df["aspect"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=stratify_labels(df),
    )

    aspect_model = build_text_classifier()
    sentiment_model = build_text_classifier()

    aspect_model.fit(x_train, y_aspect_train)
    sentiment_model.fit(x_train, y_sentiment_train)

    aspect_predictions = aspect_model.predict(x_test)
    sentiment_predictions = sentiment_model.predict(x_test)

    print("Aspect Detection Accuracy:", round(accuracy_score(y_aspect_test, aspect_predictions), 4))
    print("\nAspect Classification Report:")
    print(classification_report(y_aspect_test, aspect_predictions, zero_division=0))

    print("Sentiment Detection Accuracy:", round(accuracy_score(y_sentiment_test, sentiment_predictions), 4))
    print("\nSentiment Classification Report:")
    print(classification_report(y_sentiment_test, sentiment_predictions, zero_division=0))

    aspect_labels = sorted(df["aspect"].unique().tolist())
    joblib.dump(
        {
            "aspect_model": aspect_model,
            "sentiment_model": sentiment_model,
            "aspect_labels": aspect_labels,
            "sentiment_labels": sorted(df["sentiment"].unique().tolist()),
            "aspect_pattern": make_aspect_pattern(aspect_labels),
        },
        MODEL_PATH,
    )

    print(f"\nModel saved to: {MODEL_PATH.resolve()}")

    examples = [
        "The acting was amazing but the story was boring.",
        "The cinematography was beautiful, although the music was disappointing.",
        "The direction was fine and the acting was excellent.",
        "The movie was amazing.",
        "The film was nice.",
        "Amazing.",
    ]

    print("\nSample predictions:")
    for result in predict_aspect_sentiment(examples):
        print(f"\nReview: {result['review']}")
        for prediction in result["predictions"]:
            print(
                f"- {prediction['clause']} "
                f"=> {prediction['aspect']} - {prediction['sentiment']}"
            )


if __name__ == "__main__":
    main()
