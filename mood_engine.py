"""Loads the trained model and does prediction + word-level explanation."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from preprocess import clean_text

ROOT = Path(__file__).parent
MOODS = ["happy", "sad", "angry", "romantic"]

_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(ROOT / "models" / "mood_model.joblib")
    return _model


def load_metrics() -> dict:
    return json.loads((ROOT / "models" / "metrics.json").read_text())


def load_test_songs() -> pd.DataFrame:
    return pd.read_csv(ROOT / "models" / "test_songs.csv")


def predict(lyrics: str):
    """Returns (mood, {mood: probability}, number_of_known_words)."""
    model = get_model()
    X = model["tfidf"].transform([clean_text(lyrics)])
    known = int(X.nnz)
    probs = dict(zip(model["nb"].classes_, model["nb"].predict_proba(X)[0]))
    probs = {m: float(probs.get(m, 0.0)) for m in MOODS}
    mood = max(probs, key=probs.get) if known > 0 else "unclear"
    return mood, probs, known


def explain(lyrics: str, top_n: int = 6) -> dict:
    """Words in THIS song that pushed the model towards each mood."""
    model = get_model()
    vec, nb = model["tfidf"], model["nb"]
    X = vec.transform([clean_text(lyrics)])
    vocab = np.array(vec.get_feature_names_out())
    idx = X.nonzero()[1]
    if len(idx) == 0:
        return {m: [] for m in MOODS}
    x_vals = X.toarray()[0][idx]
    out = {}
    for i, mood in enumerate(nb.classes_):
        others = np.delete(nb.feature_log_prob_, i, axis=0).mean(axis=0)
        contrib = (nb.feature_log_prob_[i] - others)[idx] * x_vals
        order = np.argsort(contrib)[::-1][:top_n]
        out[str(mood)] = [str(vocab[idx][j]) for j in order if contrib[j] > 0]
    return out


def split_into_chunks(lyrics: str, lines_per_chunk: int = 2) -> list:
    lines = [l.strip() for l in str(lyrics).splitlines() if l.strip()]
    if len(lines) <= 1:                      # no line breaks: cut every 8 words
        w = str(lyrics).split()
        lines = [" ".join(w[i:i + 8]) for i in range(0, len(w), 8)]
    return ["\n".join(lines[i:i + lines_per_chunk]) for i in range(0, len(lines), lines_per_chunk)]


def mood_progression(lyrics: str, lines_per_chunk: int = 2) -> pd.DataFrame:
    """Predict the mood of each small part of a song, then smooth the curve."""
    rows = []
    for i, chunk in enumerate(split_into_chunks(lyrics, lines_per_chunk), 1):
        _, probs, _ = predict(chunk)
        rows.append({"part": i, "text": chunk.replace("\n", " / "), **probs})
    d = pd.DataFrame(rows)
    for m in MOODS:
        d[m + "_s"] = d[m].rolling(3, center=True, min_periods=1).mean()
    d["dominant"] = d[[m + "_s" for m in MOODS]].idxmax(axis=1).str.replace("_s", "", regex=False)
    return d
