# Lyrics Mood Detector (Naive Bayes, generated data)

A small NLP project that predicts the mood of song lyrics (**happy, sad, angry, romantic**) with a
TF-IDF + Multinomial Naive Bayes pipeline, wrapped in a Streamlit app with a pastel interface.


> A sibling project trains the same idea on real songs with AI-predicted labels.

## What it does

- **Detect mood:** paste lyrics or pick a held-out test song and see the predicted mood, the
  probability for each mood, and the words that pushed the prediction.
- **Emotional journey:** splits a song into small parts, predicts each part, and plots how the
  mood moves from start to end.
- **Model performance:** cross-validated accuracy, confusion matrix, per-mood precision/recall/F1,
  and the most mood-specific words the model learned.

## Results (on the generated data)

<img width="432" height="268" alt="Screenshot 2026-12-10 at 4 02 42 PM" src="https://github.com/user-attachments/assets/e2067ad1-c159-4ff2-b57f-a3ead5cd07ee" />

| Metric | Score |
|---|---|
| Cross-validated accuracy (5-fold) | 92.1% |
| Hold-out accuracy (240 unseen songs) | 90.8% |
| Balanced accuracy / macro F1 | 92.1% / 0.92 |
| Chance level (4 moods) | 25% |

## Mood Changes throughout the song
<img width="1119" height="436" alt="Screenshot 2026-12-10 at 4 08 20 PM" src="https://github.com/user-attachments/assets/f900c2ba-7b96-49c8-8919-a251cb3a45da" />

## Classification
<img width="522" height="534" alt="Screenshot 2026-12-10 at 4 08 45 PM" src="https://github.com/user-attachments/assets/122da966-21d0-4af8-b7cf-d19154ced014" />

## Project structure

```
app.py                 Streamlit interface
mood_engine.py         loads the model, predicts, explains words, builds the part-by-part journey
preprocess.py          text cleaning (shared by training and the app)
train.py               rebuilds models/ and assets/ from the data
requirements.txt
data/
  lyrics_mood_data.csv      songs: song_name, artist, lyrics, mood, source
models/
  mood_model.joblib        trained TF-IDF + Naive Bayes pipeline
  metrics.json             scores shown in the app
  test_songs.csv           held-out songs for the demo dropdown
assets/                charts used by the app
ipynb-ai/              Jupyter notebook version of the same pipeline
.streamlit/config.toml pastel blue theme
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

If Streamlit complains about a scikit-learn version, rebuild the model on your machine and try again:

```bash
python train.py
```

To explore the pipeline step by step, open `ipynb-ai/Lyrics_Mood_NB.ipynb` in Jupyter.

## How it works

1. Lyrics are lowercased and cleaned; common filler words are removed (negations like "not" and
   "never" are kept because they change meaning).
2. TF-IDF scores each word by how distinctive it is for a song.
3. Multinomial Naive Bayes compares those scores with what it learned about each mood and
   returns a probability for every mood.

## Limitations

- Mood labels are single-label; real songs often mix emotions.
- Bag-of-words models ignore word order and context.

## Built with

Python, scikit-learn, pandas, NumPy, Matplotlib, Streamlit.
