import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

import nltk
from nltk.tokenize import sent_tokenize

# Download tokenizer data once
nltk.download("punkt")

# ===== Paths =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
CSV_PATH = os.path.join(DATA_DIR, "data.csv")  # change if needed

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

# Make sure the CSV has these columns
if "text" not in df.columns or "headline" not in df.columns:
    raise RuntimeError("CSV must contain 'text' and 'headline' columns.")

texts = df["text"].astype(str).tolist()
summaries = df["headline"].astype(str).tolist()

print("Total articles:", len(texts))


def build_sentence_samples(article_text: str,
                           article_summary: str,
                           overlap_threshold: float = 0.2):
    """
    Given one article and its summary:
    - Split article into sentences
    - Compute simple word-overlap between each sentence and the summary
    - Label sentence as 1 if overlap is high enough, otherwise 0
    """
    sentences = sent_tokenize(article_text)
    summary_words = set(article_summary.lower().split())
    samples = []

    for s in sentences:
        s_words = set(s.lower().split())
        if not s_words:
            continue

        overlap = len(summary_words & s_words) / len(s_words)
        label = 1 if overlap >= overlap_threshold else 0
        samples.append((s, label))

    return samples


all_samples = []
for text, summ in zip(texts, summaries):
    all_samples.extend(build_sentence_samples(text, summ))

sentences = [s for s, y in all_samples]
labels = [y for s, y in all_samples]

print("Total sentence samples:", len(sentences))
print("Positive (label = 1):", sum(labels), " | Negative (label = 0):", len(labels) - sum(labels))

X_train, X_test, y_train, y_test = train_test_split(
    sentences,
    labels,
    test_size=0.1,
    random_state=42,
    stratify=labels
)

# ===== Build ML pipeline: TF-IDF + Logistic Regression =====
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=400))
])

print("Training TF-IDF + Logistic Regression model...")
pipe.fit(X_train, y_train)
print("Training done.")

y_pred = pipe.predict(X_test)
print("\nClassification report:\n")
print(classification_report(y_test, y_pred))

# ===== Save the trained model =====
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "ml_sentence_summarizer.pkl")
joblib.dump(pipe, MODEL_PATH)

print("Model saved to:", MODEL_PATH)
