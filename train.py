"""Rebuilds everything in models/ and assets/ from data/lyrics_mood_data.csv.
Run:  python train.py
"""
import json, os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import clean_text

MOODS = ["happy", "sad", "angry", "romantic"]
COLORS = {"happy": "#F7D794", "sad": "#9DB8E8", "angry": "#F2A6A6", "romantic": "#F4B6D2"}
INK = "#24456E"

os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)

df = pd.read_csv("data/lyrics_mood_data.csv")
df["clean"] = df["lyrics"].apply(clean_text)
df = df[df["clean"].str.len() > 0].reset_index(drop=True)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["mood"])


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)),
        ("nb", MultinomialNB(alpha=0.5, fit_prior=False)),
    ])


model = make_model().fit(train_df["clean"], train_df["mood"])
holdout = accuracy_score(test_df["mood"], model.predict(test_df["clean"]))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_pred = cross_val_predict(make_model(), df["clean"], df["mood"], cv=cv)
fold_acc = [accuracy_score(df["mood"].iloc[te], cv_pred[te]) for _, te in cv.split(df["clean"], df["mood"])]
report = classification_report(df["mood"], cv_pred, labels=MOODS, output_dict=True, zero_division=0)

# most mood-specific words
vec, nb = model["tfidf"], model["nb"]
vocab = np.array(vec.get_feature_names_out())
top_words = {}
for i, mood in enumerate(nb.classes_):
    others = np.delete(nb.feature_log_prob_, i, axis=0).mean(axis=0)
    top_words[str(mood)] = vocab[np.argsort(nb.feature_log_prob_[i] - others)[::-1][:12]].tolist()

metrics = {
    "moods": MOODS,
    "holdout_accuracy": holdout,
    "cv_accuracy": accuracy_score(df["mood"], cv_pred),
    "cv_std": float(np.std(fold_acc)),
    "cv_balanced_accuracy": balanced_accuracy_score(df["mood"], cv_pred),
    "cv_macro_f1": f1_score(df["mood"], cv_pred, average="macro"),
    "chance": 1 / len(MOODS),
    "n_train": len(train_df), "n_test": len(test_df), "n_total": len(df),
    "per_mood": {m: {k: report[m][k] for k in ("precision", "recall", "f1-score", "support")} for m in MOODS},
    "class_counts": df["mood"].value_counts().to_dict(),
    "top_words": top_words,
}
json.dump(metrics, open("models/metrics.json", "w"), indent=2)
joblib.dump(model, "models/mood_model.joblib")
test_df[["song_name", "artist", "lyrics", "mood"]].to_csv("models/test_songs.csv", index=False)

# charts (pastel)
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(5, 4.4))
ConfusionMatrixDisplay(confusion_matrix(df["mood"], cv_pred, labels=MOODS), display_labels=MOODS).plot(
    ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
ax.set_title("Confusion matrix (5-fold cross-validated)", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig("assets/confusion_matrix.png", dpi=170, transparent=True); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, mood in zip(axes, MOODS):
    words = Counter(" ".join(df.loc[df["mood"] == mood, "clean"]).split()).most_common(8)[::-1]
    ax.barh([w for w, _ in words], [c for _, c in words], color=COLORS[mood])
    ax.set_title(mood.title(), color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Most frequent words per mood", color=INK)
fig.tight_layout(); fig.savefig("assets/top_words.png", dpi=170, transparent=True); plt.close(fig)

counts = df["mood"].value_counts().reindex(MOODS)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.bar(counts.index, counts.values, color=[COLORS[m] for m in counts.index], width=0.6)
ax.set_title("Songs per mood", color=INK)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("assets/mood_distribution.png", dpi=170, transparent=True); plt.close(fig)

print(f"hold-out {holdout:.1%} | cross-val {metrics['cv_accuracy']:.1%} | balanced {metrics['cv_balanced_accuracy']:.1%}")
print("Saved models/ and assets/")
