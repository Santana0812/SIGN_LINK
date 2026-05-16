# ============================================================
#  MODEL.PY — Arquitectura de la red neuronal LSTM
# ============================================================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization,
    Bidirectional, Input
)
from tensorflow.keras.regularizers import l2
from constants import MAX_LENGTH_FRAMES, KEYPOINTS_SIZE


def build_model(num_actions: int) -> Sequential:
    """
    Red LSTM bidireccional con regularización.
    Entrada: (batch, MAX_LENGTH_FRAMES, KEYPOINTS_SIZE)
    Salida:  (batch, num_actions)  — softmax
    """
    model = Sequential([
        Input(shape=(MAX_LENGTH_FRAMES, KEYPOINTS_SIZE)),

        # ── Bloque 1 ──────────────────────────────────────────
        Bidirectional(LSTM(128, return_sequences=True,
                           kernel_regularizer=l2(1e-4))),
        BatchNormalization(),
        Dropout(0.3),

        # ── Bloque 2 ──────────────────────────────────────────
        Bidirectional(LSTM(128, return_sequences=True,
                           kernel_regularizer=l2(1e-4))),
        BatchNormalization(),
        Dropout(0.3),

        # ── Bloque 3 ──────────────────────────────────────────
        Bidirectional(LSTM(64, return_sequences=False,
                           kernel_regularizer=l2(1e-4))),
        BatchNormalization(),
        Dropout(0.3),

        # ── Clasificador ──────────────────────────────────────
        Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dense(num_actions, activation="softmax"),
    ])

    return model


if __name__ == "__main__":
    m = build_model(50)
    m.summary()
