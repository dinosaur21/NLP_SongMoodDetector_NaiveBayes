"""Text cleaning shared by training and the app. Keep it identical in both places."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

KEEP = {"not", "no", "never", "nor"}          # words that flip meaning
STOP = set(ENGLISH_STOP_WORDS) - KEEP


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", " ", text)       # [Chorus] style tags
    text = re.sub(r"['\u2019]", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in STOP and len(w) > 1)
