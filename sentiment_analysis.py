# ============================================================
#  Sentiment Analysis on Twitter Data - AI Internship Project
#  Author : Your Name  |  Internship: CodecTechnologies
#  Tech   : Python | NLTK | scikit-learn | matplotlib
# ============================================================

import argparse
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import re, string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from xquik_export import load_xquik_rows

DEFAULT_INPUT_PATH = Path(__file__).with_name("twitter_sentiment_data.csv")
DEFAULT_OUTPUT_PATH = Path(__file__).with_name("sentiment_analysis_results.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and visualize sentiment models for tweet text.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input CSV or Xquik export path.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output chart image path.")
    parser.add_argument("--xquik-export", action="store_true", help="Read input as an exported Xquik JSON, JSONL, or CSV file.")
    return parser.parse_args()


args = parse_args()

print("=" * 55)
print("  🐦 SENTIMENT ANALYSIS ON TWITTER DATA")
print("     AI Internship Project - CodecTechnologies")
print("=" * 55)

# 1. LOAD DATA
print("\n[1/6] Loading dataset ...")
if args.xquik_export:
    df = pd.DataFrame(load_xquik_rows(args.input))
else:
    df = pd.read_csv(args.input)
print(f"      Total tweets: {len(df)}")
if "sentiment" in df.columns:
    print(df["sentiment"].value_counts())

# 2. TEXT PREPROCESSING
print("\n[2/6] Preprocessing text ...")
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_tweet(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # remove URLs
    text = re.sub(r"@\w+|#\w+", "", text)             # remove mentions/hashtags
    text = re.sub(r"[^a-z\s]", "", text)              # remove special chars
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

df["clean_tweet"] = df["tweet"].apply(clean_tweet)
print("      Sample cleaned tweet:")
print(f"      Original : {df['tweet'].iloc[0][:60]}...")
print(f"      Cleaned  : {df['clean_tweet'].iloc[0][:60]}...")

# 3. VADER SENTIMENT SCORES
print("\n[3/6] Adding VADER sentiment scores ...")
sia = SentimentIntensityAnalyzer()
df["vader_compound"] = df["tweet"].apply(lambda x: sia.polarity_scores(x)["compound"])
df["vader_pos"]      = df["tweet"].apply(lambda x: sia.polarity_scores(x)["pos"])
df["vader_neg"]      = df["tweet"].apply(lambda x: sia.polarity_scores(x)["neg"])
df["vader_neu"]      = df["tweet"].apply(lambda x: sia.polarity_scores(x)["neu"])
if "sentiment" not in df.columns:
    df["sentiment"] = np.select(
        [df["vader_compound"] > 0.05, df["vader_compound"] < -0.05],
        ["positive", "negative"],
        default="neutral",
    )
    print("      Added VADER-derived sentiment labels for unlabeled input.")

# 4. TF-IDF + TRAIN/TEST
print("\n[4/6] Vectorizing & splitting ...")
label_map = {"positive": 2, "neutral": 1, "negative": 0}
df["label"] = df["sentiment"].map(label_map)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf.fit_transform(df["clean_tweet"])
y = df["label"].values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"      Train: {X_tr.shape[0]} | Test: {X_te.shape[0]}")

# 5. TRAIN MODELS
print("\n[5/6] Training models ...")
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Naive Bayes"        : MultinomialNB(),
    "Linear SVM"         : LinearSVC(random_state=42, max_iter=2000),
}
results = {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    acc  = accuracy_score(y_te, pred)
    f1   = f1_score(y_te, pred, average="weighted")
    results[name] = {"model": m, "pred": pred, "acc": acc, "f1": f1}
    print(f"   {name:<22} Accuracy={acc:.4f}  F1={f1:.4f}")

best_name = max(results, key=lambda k: results[k]["acc"])
best      = results[best_name]
print(f"\n   ✅ Best Model -> {best_name}  (Accuracy={best['acc']:.4f})")

# 6. PLOTS
print("\n[6/6] Generating visualizations ...")
label_names = ["Negative", "Neutral", "Positive"]
colors      = ["#F44336", "#FF9800", "#4CAF50"]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Sentiment Analysis on Twitter Data", fontsize=16, fontweight="bold")

# Plot 1 - Sentiment distribution
ax = axes[0,0]
counts = df["sentiment"].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=["#4CAF50","#F44336","#FF9800"], alpha=0.85, edgecolor="white")
for bar, v in zip(bars, counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
            str(v), ha="center", fontweight="bold")
ax.set_title("Tweet Sentiment Distribution")
ax.set_ylabel("Count"); ax.grid(alpha=0.3, axis="y")

# Plot 2 - VADER compound score distribution
ax = axes[0,1]
for sentiment, color in zip(["positive","neutral","negative"], colors[::-1]):
    subset = df[df["sentiment"]==sentiment]["vader_compound"]
    ax.hist(subset, bins=30, alpha=0.6, color=color, label=sentiment)
ax.set_title("VADER Compound Score Distribution")
ax.set_xlabel("Compound Score"); ax.set_ylabel("Frequency")
ax.legend(); ax.grid(alpha=0.3)

# Plot 3 - Confusion matrix (best model)
ax = axes[0,2]
cm = confusion_matrix(y_te, best["pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=label_names, yticklabels=label_names)
ax.set_title(f"Confusion Matrix\n({best_name})")
ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")

# Plot 4 - Model accuracy comparison
ax = axes[1,0]
names = list(results.keys())
accs  = [results[n]["acc"] for n in names]
f1s   = [results[n]["f1"]  for n in names]
x = np.arange(len(names)); w = 0.35
ax.bar(x-w/2, accs, width=w, label="Accuracy", color="#2196F3", alpha=0.85)
ax.bar(x+w/2, f1s,  width=w, label="F1 Score", color="#9C27B0", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=12, fontsize=8)
ax.set_ylim(0, 1.1); ax.set_title("Model Comparison")
ax.set_ylabel("Score"); ax.legend(); ax.grid(alpha=0.3, axis="y")
for i, (a, f) in enumerate(zip(accs, f1s)):
    ax.text(i-w/2, a+0.01, f"{a:.3f}", ha="center", fontsize=7, fontweight="bold")
    ax.text(i+w/2, f+0.01, f"{f:.3f}", ha="center", fontsize=7, fontweight="bold")

# Plot 5 - VADER scores by sentiment (boxplot)
ax = axes[1,1]
data_box = [df[df["sentiment"]==s]["vader_compound"].values
            for s in ["negative","neutral","positive"]]
bp = ax.boxplot(data_box, labels=["Negative","Neutral","Positive"],
                patch_artist=True, notch=False)
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_title("VADER Compound Score by Sentiment")
ax.set_ylabel("Compound Score"); ax.grid(alpha=0.3, axis="y")
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)

# Plot 6 - Top TF-IDF words per class (LR coefficients)
ax = axes[1,2]
lr_model  = results["Logistic Regression"]["model"]
feature_names = np.array(tfidf.get_feature_names_out())
top_n = 8
all_words, all_scores, all_colors = [], [], []
class_colors = ["#F44336","#FF9800","#4CAF50"]
for cls_idx, (cls_name, col) in enumerate(zip(label_names, class_colors)):
    coef = lr_model.coef_[cls_idx]
    top_idx = np.argsort(coef)[-top_n:]
    for i in top_idx:
        all_words.append(f"{feature_names[i]} ({cls_name[:3]})")
        all_scores.append(coef[i])
        all_colors.append(col)
sorted_idx = np.argsort(all_scores)
ax.barh([all_words[i] for i in sorted_idx],
        [all_scores[i] for i in sorted_idx],
        color=[all_colors[i] for i in sorted_idx], alpha=0.8)
ax.set_title("Top Keywords per Sentiment Class")
ax.set_xlabel("TF-IDF Coefficient"); ax.grid(alpha=0.3, axis="x")
ax.tick_params(axis="y", labelsize=7)

plt.tight_layout()
out = args.output
Path(out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print("      Charts saved ✅")

# CLASSIFICATION REPORT
print(f"\n{'─'*55}")
print(f"  CLASSIFICATION REPORT - {best_name}")
print(f"{'─'*55}")
print(classification_report(y_te, best["pred"], target_names=label_names))

# LIVE DEMO
print("─"*55)
print("  🎯 LIVE PREDICTION DEMO")
print("─"*55)
test_tweets = [
    "I absolutely love this product, best thing ever!",
    "Terrible quality, complete waste of money!",
    "Package arrived today, seems okay I guess",
    "Amazing customer service, very happy with purchase",
    "Horrible experience, never ordering again",
]
best_model = results[best_name]["model"]
rev_map = {2:"✅ Positive", 1:"⚪ Neutral", 0:"❌ Negative"}
for tweet in test_tweets:
    cleaned = clean_tweet(tweet)
    vec     = tfidf.transform([cleaned])
    pred    = best_model.predict(vec)[0]
    vader   = sia.polarity_scores(tweet)["compound"]
    print(f"  Tweet  : {tweet[:50]}...")
    print(f"  Result : {rev_map[pred]}  |  VADER: {vader:+.3f}\n")

print("─"*55)
print(f"  🏆 Best Model : {best_name}")
print(f"  📊 Accuracy   : {best['acc']:.4f}")
print(f"  📈 F1 Score   : {best['f1']:.4f}")
print("─"*55)
print("\n✅ Project 2 Complete! Upload to GitHub.\n")
