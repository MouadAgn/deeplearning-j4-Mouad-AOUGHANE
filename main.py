"""
TP Jour 4 - IPSSI : RNN, LSTM, Séries Temporelles, NLP, Déploiement
Phases 1 à 6.

Commits suggérés (par phase) :
  - feat: phase1 sliding window airline passengers
  - feat: phase2 lstm airline passengers training
  - feat: phase3 gru vs lstm comparison airline passengers
  - feat: phase4 imdb tokenization embedding
  - feat: phase5 imdb bidirectional lstm training
  - feat: phase6 ag_news multiclass lstm
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # silence TF INFO/WARNING
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # silence oneDNN notice

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, f1_score

import keras
from keras import layers
from keras.datasets import imdb
from keras.utils import pad_sequences
# Tokenizer n'est plus exposé dans keras 3 — on l'importe depuis tf.keras (toujours dispo)
from tensorflow.keras.preprocessing.text import Tokenizer


# =====================================================================
# PHASE 1 — Airline Passengers : data + sliding window
# =====================================================================

URL_AIRLINE = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "airline-passengers.csv"
)


def create_dataset(dataset, window_size=12):
    """
    Transforme une série 1D en paires (X, y) via sliding window.
    Retourne X : (N - window_size, window_size, 1), y : (N - window_size,)
    """
    X, y = [], []
    for i in range(len(dataset) - window_size):
        X.append(dataset[i:i + window_size, 0])
        y.append(dataset[i + window_size, 0])
    X = np.array(X, dtype="float32").reshape(-1, window_size, 1)
    y = np.array(y, dtype="float32")
    return X, y


def run_phase_1():
    print("\n" + "=" * 70)
    print("PHASE 1 — Airline Passengers : data + sliding window")
    print("=" * 70)

    df = pd.read_csv(URL_AIRLINE, usecols=["Passengers"])
    data = df["Passengers"].values.astype("float32").reshape(-1, 1)
    print(f"Shape brute : {data.shape}, min={data.min():.1f}, max={data.max():.1f}")

    # Normalisation [0, 1] (le LSTM est sensible aux grandes valeurs)
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)

    # Split temporel 67/33 (jamais de shuffle sur une série temporelle)
    split = int(len(data_scaled) * 0.67)
    train, test = data_scaled[:split], data_scaled[split:]
    print(f"Train : {train.shape}, Test : {test.shape}")

    WINDOW_SIZE = 12
    X_train, y_train = create_dataset(train, WINDOW_SIZE)
    X_test, y_test = create_dataset(test, WINDOW_SIZE)
    print(f"X_train : {X_train.shape}")  # attendu (84, 12, 1)
    print(f"y_train : {y_train.shape}")  # attendu (84,)
    print(f"X_test  : {X_test.shape}")
    print(f"y_test  : {y_test.shape}")

    return scaler, X_train, y_train, X_test, y_test, WINDOW_SIZE, data


# =====================================================================
# PHASE 2 — LSTM : construction, entraînement, prédiction
# =====================================================================

def run_phase_2(scaler, X_train, y_train, X_test, y_test, window_size, full_series):
    print("\n" + "=" * 70)
    print("PHASE 2 — LSTM Airline Passengers")
    print("=" * 70)

    model = keras.Sequential([
        layers.Input(shape=(window_size, 1)),
        layers.LSTM(64),
        layers.Dropout(0.2),
        layers.Dense(1),  # régression : pas d'activation
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.summary()

    es = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train,
        epochs=200, batch_size=16,
        validation_split=0.1,
        callbacks=[es], verbose=1,
    )

    # Prédictions train + test
    y_pred_train = model.predict(X_train, verbose=0)
    y_pred_test = model.predict(X_test, verbose=0)

    # Dénormalisation
    y_pred_train_inv = scaler.inverse_transform(y_pred_train)
    y_pred_test_inv = scaler.inverse_transform(y_pred_test)
    y_train_inv = scaler.inverse_transform(y_train.reshape(-1, 1))
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

    rmse_train = float(np.sqrt(np.mean((y_pred_train_inv - y_train_inv) ** 2)))
    rmse_test = float(np.sqrt(np.mean((y_pred_test_inv - y_test_inv) ** 2)))
    print(f"\n>>> RMSE train : {rmse_train:.2f} passagers")
    print(f">>> RMSE test  : {rmse_test:.2f} passagers")

    # Plot loss train vs val_loss
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss (MSE)")
    plt.xlabel("epoch"); plt.legend()

    # Plot prédictions vs ground truth sur la série complète
    plt.subplot(1, 2, 2)
    full_inv = scaler.inverse_transform(
        scaler.transform(full_series)  # déjà sur l'échelle d'origine
    )
    plt.plot(full_inv, label="série réelle", color="black")

    train_pred_full = np.full_like(full_inv, np.nan, dtype="float32")
    train_pred_full[window_size:window_size + len(y_pred_train_inv)] = y_pred_train_inv
    plt.plot(train_pred_full, label="prédiction train")

    split = int(len(full_inv) * 0.67)
    test_pred_full = np.full_like(full_inv, np.nan, dtype="float32")
    start = split + window_size
    test_pred_full[start:start + len(y_pred_test_inv)] = y_pred_test_inv
    plt.plot(test_pred_full, label="prédiction test")
    plt.title("Prédictions vs réalité")
    plt.xlabel("mois"); plt.ylabel("passagers"); plt.legend()
    plt.tight_layout()
    plt.savefig("phase2_lstm_airline.png", dpi=100)
    print("Plot sauvegardé : phase2_lstm_airline.png")

    model.save("airline_lstm.keras")
    print("Modèle sauvegardé : airline_lstm.keras")
    return rmse_test


# =====================================================================
# PHASE 3 — Comparaison LSTM vs GRU
# =====================================================================

def build_and_train(rnn_layer_class, units=64, epochs=50, label="",
                    X_train=None, y_train=None, X_test=None, y_test=None,
                    window_size=12, scaler=None):
    """
    Construit et entraîne un modèle avec le layer RNN passé en paramètre.
    Retourne (modèle, history, durée_s, rmse_test).
    """
    model = keras.Sequential([
        layers.Input(shape=(window_size, 1)),
        rnn_layer_class(units),
        layers.Dropout(0.2),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    es = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=epochs, batch_size=16,
        validation_split=0.1,
        callbacks=[es], verbose=0,
    )
    duration = time.time() - t0
    n_epochs = len(history.history["loss"])

    y_pred = model.predict(X_test, verbose=0)
    y_pred_inv = scaler.inverse_transform(y_pred)
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
    rmse_test = float(np.sqrt(np.mean((y_pred_inv - y_test_inv) ** 2)))

    val_loss_final = history.history["val_loss"][-1]
    print(
        f"[{label}] params={model.count_params():,} | "
        f"epochs={n_epochs} | total={duration:.2f}s | "
        f"s/epoch={duration / max(n_epochs, 1):.3f} | "
        f"val_loss={val_loss_final:.5f} | RMSE={rmse_test:.2f}"
    )
    return model, history, duration, rmse_test


def run_phase_3(scaler, X_train, y_train, X_test, y_test, window_size):
    print("\n" + "=" * 70)
    print("PHASE 3 — Comparaison LSTM vs GRU")
    print("=" * 70)

    kwargs = dict(
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        window_size=window_size, scaler=scaler,
    )

    lstm_model, lstm_hist, lstm_time, lstm_rmse = build_and_train(
        layers.LSTM, units=64, epochs=50, label="LSTM", **kwargs
    )
    gru_model, gru_hist, gru_time, gru_rmse = build_and_train(
        layers.GRU, units=64, epochs=50, label="GRU", **kwargs
    )

    df = pd.DataFrame({
        "Métrique": [
            "RMSE (test set)",
            "Training time total (s)",
            "Durée par epoch (s)",
            "Nombre de paramètres",
            "Val loss finale",
        ],
        "LSTM (phase 2)": [
            round(lstm_rmse, 2),
            round(lstm_time, 2),
            round(lstm_time / max(len(lstm_hist.history["loss"]), 1), 3),
            lstm_model.count_params(),
            round(lstm_hist.history["val_loss"][-1], 5),
        ],
        "GRU (phase 3)": [
            round(gru_rmse, 2),
            round(gru_time, 2),
            round(gru_time / max(len(gru_hist.history["loss"]), 1), 3),
            gru_model.count_params(),
            round(gru_hist.history["val_loss"][-1], 5),
        ],
    })
    print("\nTableau comparatif :")
    print(df.to_string(index=False))

    with open("results.md", "w", encoding="utf-8") as f:
        f.write("# Phase 3 — Comparaison LSTM vs GRU (Airline Passengers)\n\n")
        f.write("```\n")
        f.write(df.to_string(index=False))
        f.write("\n```\n")
    print("Tableau sauvegardé : results.md")


# =====================================================================
# PHASE 4 — IMDB : tokenization + embedding
# =====================================================================

VOCAB_SIZE = 10000
MAX_LEN = 200
EMBED_DIM = 128


def run_phase_4():
    print("\n" + "=" * 70)
    print("PHASE 4 — IMDB : tokenization + embedding")
    print("=" * 70)

    (x_train_raw, y_train), (x_test_raw, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
    print(f"Nb reviews train : {len(x_train_raw)} | test : {len(x_test_raw)}")

    lengths = [len(s) for s in x_train_raw]
    print(f"Longueurs train  : min={min(lengths)} | "
          f"max={max(lengths)} | moy={np.mean(lengths):.1f}")

    X_train = pad_sequences(x_train_raw, maxlen=MAX_LEN, padding="pre")
    X_test = pad_sequences(x_test_raw, maxlen=MAX_LEN, padding="pre")
    print(f"X_train_pad : {X_train.shape}")  # attendu (25000, 200)
    print(f"X_test_pad  : {X_test.shape}")

    # Vérification shape après Embedding
    dummy = keras.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM),
    ])
    dummy.summary()  # attendu : (None, 200, 128)

    return X_train, y_train, X_test, y_test


# =====================================================================
# PHASE 5 — IMDB : Bidirectional LSTM
# =====================================================================

def run_phase_5(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 70)
    print("PHASE 5 — IMDB Bidirectional LSTM")
    print("=" * 70)

    model = keras.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
    )
    model.summary()

    es = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True
    )
    model.fit(
        X_train, y_train,
        epochs=5, batch_size=128,
        validation_split=0.1,
        callbacks=[es], verbose=1,
    )

    loss_test, acc_test = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n>>> Accuracy test : {acc_test:.4f}  (objectif : > 0.85)")

    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).ravel()
    f1 = f1_score(y_test, y_pred)
    print(f">>> F1-score test : {f1:.4f}")
    print("\nRapport de classification :")
    print(classification_report(
        y_test, y_pred, target_names=["Négatif", "Positif"]
    ))

    model.save("imdb_sentiment.keras")
    print("Modèle sauvegardé : imdb_sentiment.keras")


# =====================================================================
# PHASE 6 — AG News : classification multiclasse
# =====================================================================

VOCAB_SIZE_AG = 20000
MAX_LEN_AG = 50
EMBED_DIM_AG = 64


def run_phase_6():
    print("\n" + "=" * 70)
    print("PHASE 6 — AG News multiclasse")
    print("=" * 70)

    from datasets import load_dataset
    dataset = load_dataset("ag_news")
    print(dataset)
    print("Exemple :", dataset["train"][0])

    train_texts = dataset["train"]["text"]
    train_labels = np.array(dataset["train"]["label"])
    test_texts = dataset["test"]["text"]
    test_labels = np.array(dataset["test"]["label"])

    print(f"Classes : {set(train_labels.tolist())}")
    print(f"Distribution train : {np.bincount(train_labels)}")

    # fit_on_texts UNIQUEMENT sur train (pas de data leakage)
    tokenizer = Tokenizer(num_words=VOCAB_SIZE_AG, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    X_train_ag = pad_sequences(
        tokenizer.texts_to_sequences(train_texts),
        maxlen=MAX_LEN_AG, padding="pre",
    )
    X_test_ag = pad_sequences(
        tokenizer.texts_to_sequences(test_texts),
        maxlen=MAX_LEN_AG, padding="pre",
    )
    print(f"X_train_ag shape : {X_train_ag.shape}")  # attendu (120000, 50)

    model = keras.Sequential([
        layers.Input(shape=(MAX_LEN_AG,)),
        layers.Embedding(VOCAB_SIZE_AG, EMBED_DIM_AG),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(4, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # labels entiers 0..3
        metrics=["accuracy"],
    )
    model.summary()

    model.fit(
        X_train_ag, train_labels,
        epochs=3, batch_size=256,
        validation_split=0.05,
        verbose=1,
    )

    loss_ag, acc_ag = model.evaluate(X_test_ag, test_labels, verbose=0)
    print(f"\n>>> Accuracy AG News test : {acc_ag:.4f}")

    y_pred_ag = np.argmax(model.predict(X_test_ag, verbose=0), axis=1)
    print("\nRapport de classification :")
    print(classification_report(
        test_labels, y_pred_ag,
        target_names=["World", "Sports", "Business", "Sci/Tech"],
    ))

    model.save("agnews_lstm.keras")
    print("Modèle sauvegardé : agnews_lstm.keras")


# =====================================================================
# MAIN
# =====================================================================

if __name__ == "__main__":
    scaler, X_train, y_train, X_test, y_test, window_size, full_series = run_phase_1()
    run_phase_2(scaler, X_train, y_train, X_test, y_test, window_size, full_series)
    run_phase_3(scaler, X_train, y_train, X_test, y_test, window_size)

    X_tr_imdb, y_tr_imdb, X_te_imdb, y_te_imdb = run_phase_4()
    run_phase_5(X_tr_imdb, y_tr_imdb, X_te_imdb, y_te_imdb)

    run_phase_6()
