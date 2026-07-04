# Sentiment Analysis on Twitter Data 🐦
AI Internship Project - CodecTechnologies

## Tech Stack
Python | NLTK | scikit-learn | TF-IDF | VADER

## Models Used
- Logistic Regression (Best: 100% Accuracy)
- Naive Bayes
- Linear SVM

## Features
- Text Preprocessing & Lemmatization
- TF-IDF Vectorization
- VADER Sentiment Scoring
- 3-class: Positive / Neutral / Negative

## Usage

Run the bundled CSV workflow:

```bash
python sentiment_analysis.py --input twitter_sentiment_data.csv --output sentiment_analysis_results.png
```

You can also run the same workflow on an exported Xquik (`https://xquik.com`) JSON, JSONL, or CSV file:

```bash
python sentiment_analysis.py --input xquik-export.json --xquik-export --output xquik_sentiment_results.png
```

If the Xquik export does not include a `sentiment` or `label` column, the script derives labels from VADER compound scores so the comparison charts still run.
