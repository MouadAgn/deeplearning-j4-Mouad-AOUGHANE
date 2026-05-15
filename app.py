"""
Phase 7 — WebApp Streamlit : inférence IMDB Sentiment
Lancement : streamlit run app.py

Commit suggéré : feat: phase7 streamlit webapp imdb inference
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import streamlit as st

import keras
from keras.datasets import imdb
from keras.utils import pad_sequences

VOCAB_SIZE = 10000
MAX_LEN = 200
MODEL_PATH = "imdb_sentiment.keras"


@st.cache_resource
def load_model():
    """Chargement unique du modèle entraîné en phase 5."""
    return keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_word_index():
    """
    word_index Keras IMDB : les indices stockés dans les datasets sont décalés
    de +3 (0=<PAD>, 1=<START>, 2=<OOV>, 3=unused).
    """
    word_index = imdb.get_word_index()
    word_index = {w: (i + 3) for w, i in word_index.items()}
    word_index["<PAD>"] = 0
    word_index["<START>"] = 1
    word_index["<OOV>"] = 2
    return word_index


def preprocess_text(text: str, word_index: dict,
                    max_len: int = MAX_LEN, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """Tokenize une review brute et la padde à max_len."""
    tokens = text.lower().split()
    ids = [1]  # <START>
    for w in tokens:
        idx = word_index.get(w, 2)  # <OOV> si inconnu
        if idx >= vocab_size:
            idx = 2  # hors vocab tronqué
        ids.append(idx)
    return pad_sequences([ids], maxlen=max_len, padding="pre")


# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.set_page_config(page_title="IMDB Sentiment", page_icon="🎬")
st.title("🎬 Analyse de sentiment IMDB")
st.write(
    "Saisissez une review de film **en anglais**. Le modèle "
    "(Bidirectional LSTM entraîné sur IMDB) prédit si elle est "
    "positive ou négative, avec un score de confiance."
)
st.caption(
    f"Note : les textes de plus de **{MAX_LEN} mots** sont tronqués "
    "(padding='pre', vocabulaire = top 10 000 mots IMDB)."
)

model = load_model()
word_index = load_word_index()

user_input = st.text_area(
    "Votre review :",
    height=180,
    placeholder="This movie was absolutely fantastic, the acting was great...",
)

if st.button("Analyser", type="primary"):
    if not user_input or not user_input.strip():
        st.warning("⚠️ Veuillez saisir une review non vide.")
    else:
        x = preprocess_text(user_input, word_index)
        proba = float(model.predict(x, verbose=0)[0][0])

        if proba >= 0.5:
            label = "POSITIF 😀"
            confidence = proba
            st.success(f"Sentiment : **{label}**")
        else:
            label = "NÉGATIF 😞"
            confidence = 1.0 - proba
            st.error(f"Sentiment : **{label}**")

        st.metric("Score de confiance", f"{confidence * 100:.2f} %")
        st.progress(min(max(confidence, 0.0), 1.0))

        with st.expander("Détails techniques"):
            st.write(f"Probabilité brute (classe positive) : `{proba:.4f}`")
            st.write(f"Nombre de mots saisis : `{len(user_input.split())}`")
            st.write(f"Tronqué/paddé à : `{MAX_LEN}` tokens")
