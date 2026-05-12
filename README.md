# Movie Review Sentiment Analysis

This project predicts movie review sentiment, detects aspect-based sentiment, and generates a brief review summary using Gemini when an API key is available.

## Features

- Train an overall movie review sentiment model using the IMDB dataset.
- Train an aspect-based sentiment model for categories such as acting, story, music, direction, and cinematography.
- Detect multiple aspect sentiments from a single review by splitting the review into clauses.
- Summarize a group of reviews using Gemini API.
- Fall back to a local summary if Gemini is not configured or quota is unavailable.
- Run everything through a Flask web app or JSON API.

## Project Files

```text
train_imdb_sentiment.py        Train the overall positive/negative sentiment model
train_aspect_sentiment.py      Train the aspect-based sentiment model
train_bert_sentiment.py        Optional BERT fine-tuning script
summarizer.py                  Command-line review analyzer and summarizer
app.py                         Flask web app and API
requirements_flask.txt         Required packages for the Flask app
.env.example                   Example Gemini API configuration
imdb_sentiment_model.joblib    Saved overall sentiment model
aspect_sentiment_model.joblib  Saved aspect sentiment model
```

## Installation

Install the required packages:

```powershell
pip install -r requirements_flask.txt
```

If you are using Anaconda, first activate your environment:

```powershell
conda activate base
pip install -r requirements_flask.txt
```

## Gemini API Setup

Create a `.env` file in the same folder as `summarizer.py` and `app.py`.

Example:

```text
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash-lite
```

Do not paste your API key directly into the Python files. Keep it in `.env`.

If Gemini quota is exhausted or the package is not installed, the app will still produce a local summary.

## Train Overall Sentiment Model

This script trains a positive/negative sentiment model using the IMDB dataset:

```powershell
python train_imdb_sentiment.py
```

It saves:

```text
imdb_sentiment_model.joblib
```

## Train Aspect Sentiment Model

This script trains two models:

- Aspect classifier
- Aspect sentiment classifier

Run:

```powershell
python train_aspect_sentiment.py
```

It saves:

```text
aspect_sentiment_model.joblib
```

The aspect model supports:

```text
acting
cinematography
direction
music
story
```

The sentiment model supports:

```text
positive
negative
neutral
```

## Run the Command-Line Summarizer

Run:

```powershell
python summarizer.py
```

The script asks how many reviews you want to enter, then prints:

- Review-level sentiment
- Overall sentiment
- Clause-level aspect sentiment
- Brief summary

Example review:

```text
The acting was amazing but the story was boring.
```

Example aspect output:

```text
acting - positive: The acting was amazing
story - negative: the story was boring
```

## Run the Flask App

Start the Flask server:

```powershell
python app.py
```

Open this URL in your browser:

```text
http://127.0.0.1:5000
```

Enter one review per line and click **Analyze Reviews**.

## API Usage

The Flask app also provides a JSON API.

Endpoint:

```text
POST http://127.0.0.1:5000/api/analyze
```

Example request body:

```json
{
  "reviews": [
    "The acting was amazing but the story was boring.",
    "The music was beautiful and the visuals were excellent."
  ]
}
```

Example response:

```json
{
  "overall_sentiment": "mixed",
  "summary": "The overall review sentiment is mixed...",
  "review_predictions": [
    {
      "review": "The acting was amazing but the story was boring.",
      "sentiment": "negative"
    }
  ],
  "aspect_predictions": [
    {
      "review": "The acting was amazing but the story was boring.",
      "clause": "The acting was amazing",
      "aspect": "acting",
      "sentiment": "positive"
    },
    {
      "review": "The acting was amazing but the story was boring.",
      "clause": "the story was boring",
      "aspect": "story",
      "sentiment": "negative"
    }
  ]
}
```

## Notes

- The overall sentiment model predicts one sentiment per full review.
- The aspect sentiment model splits reviews into smaller clauses before prediction.
- Gemini is used only for generating the final natural-language summary.
- If Gemini returns a quota error, the app automatically uses the local summary.
- Keep `.env` private and do not upload it publicly.

