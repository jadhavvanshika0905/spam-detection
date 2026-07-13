"""
train_model.py
--------------
Run this ONCE to train the model on the dataset.
It saves 3 files: model.pkl, vectorizer.pkl, metrics.pkl
The Streamlit app (app.py) then just LOADS these files instantly
instead of re-training every time someone opens the app.

Run with:  python train_model.py
"""

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from utils import clean_text

print("Step 1: Loading dataset...")
df = pd.read_csv("data/spam.csv")
df = df.dropna(subset=["label", "message"])
print(f"  -> {len(df)} messages loaded ({(df['label']=='spam').sum()} spam, {(df['label']=='ham').sum()} ham)")

print("Step 2: Cleaning text (lowercase, remove stopwords, stem)...")
df["clean_message"] = df["message"].apply(clean_text)

print("Step 3: Splitting into train (80%) and test (20%) sets...")
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)

print("Step 4: Converting text into TF-IDF numeric vectors...")
vectorizer = TfidfVectorizer(max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Step 5: Training the Naive Bayes classifier...")
model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Step 6: Evaluating on the held-out test set...")
y_pred = model.predict(X_test_vec)

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, pos_label="spam"),
    "recall": recall_score(y_test, y_pred, pos_label="spam"),
    "f1": f1_score(y_test, y_pred, pos_label="spam"),
    "confusion_matrix": confusion_matrix(y_test, y_pred, labels=["ham", "spam"]).tolist(),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "spam_count": int((df["label"] == "spam").sum()),
    "ham_count": int((df["label"] == "ham").sum()),
}

print("\n--- RESULTS ---")
for k, v in metrics.items():
    print(f"{k}: {v}")

print("\nStep 7: Saving model, vectorizer, and metrics to disk...")
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(metrics, open("metrics.pkl", "wb"))

print("\nDone! Now run: streamlit run app.py")
