# ============================================================
#  TRAINING_MODEL.PY — Entrenamiento de la red LSTM
# ============================================================

import os
import json
import numpy as np
import h5py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

from constants import (
    KEYPOINTS_DIR, MODELS_DIR, MODEL_NAME,
    EPOCHS, BATCH_SIZE, MAX_LENGTH_FRAMES, KEYPOINTS_SIZE
)
from model import build_model


# ── 1. Cargar datos ──────────────────────────────────────────

def load_dataset(keypoints_dir: str):
    X, y = [], []
    actions = sorted([
        d for d in os.listdir(keypoints_dir)
        if os.path.isdir(os.path.join(keypoints_dir, d))
    ])

    if not actions:
        raise FileNotFoundError(f"No hay señas en {keypoints_dir}")

    print(f"📊 Señas: {len(actions)}  →  {actions}\n")

    for action in actions:
        action_dir = os.path.join(keypoints_dir, action)
        files = [f for f in os.listdir(action_dir) if f.endswith(".h5")]
        for fname in files:
            fpath = os.path.join(action_dir, fname)
            with h5py.File(fpath, "r") as hf:
                kps = hf["keypoints"][:]           # (T, KEYPOINTS_SIZE)
            if kps.shape != (MAX_LENGTH_FRAMES, KEYPOINTS_SIZE):
                print(f"  ⚠️  Shape inesperado en {fpath}: {kps.shape} — omitido")
                continue
            X.append(kps)
            y.append(action)

    return np.array(X, dtype=np.float32), np.array(y), actions


def main():
    print("=" * 55)
    print("  ENTRENAMIENTO — LSC LSTM")
    print("=" * 55)

    # ── Datos ────────────────────────────────────────────────
    X, y_raw, actions = load_dataset(KEYPOINTS_DIR)
    print(f"Muestras cargadas: {len(X)}")
    print(f"Shape X: {X.shape}\n")

    # Codificación de etiquetas
    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    y_cat = to_categorical(y_enc, num_classes=len(actions))

    # División train / val
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.15, random_state=42, stratify=y_enc
    )
    print(f"Train: {len(X_train)}  |  Val: {len(X_val)}\n")

    # ── Modelo ───────────────────────────────────────────────
    model = build_model(len(actions))
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    # ── Callbacks ────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, MODEL_NAME + ".keras")
    callbacks = [
        ModelCheckpoint(
            model_path, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        EarlyStopping(
            monitor="val_loss", patience=25,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=10, min_lr=1e-6, verbose=1
        ),
        TensorBoard(log_dir=os.path.join(MODELS_DIR, "logs")),
    ]

    # ── Entrenamiento ─────────────────────────────────────────
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    # ── Guardar metadatos ────────────────────────────────────
    meta = {
        "actions":          actions,
        "max_length_frames": MAX_LENGTH_FRAMES,
        "keypoints_size":   KEYPOINTS_SIZE,
        "num_classes":      len(actions),
    }
    meta_path = os.path.join(MODELS_DIR, MODEL_NAME + "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Modelo guardado: {model_path}")
    print(f"✅ Metadatos:       {meta_path}")

    # ── Gráficas ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"],     label="Train acc")
    ax1.plot(history.history["val_accuracy"], label="Val acc")
    ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(True)

    ax2.plot(history.history["loss"],     label="Train loss")
    ax2.plot(history.history["val_loss"], label="Val loss")
    ax2.set_title("Loss"); ax2.legend(); ax2.grid(True)

    fig.tight_layout()
    plot_path = os.path.join(MODELS_DIR, "training_history.png")
    plt.savefig(plot_path, dpi=150)
    plt.show()
    print(f"📈 Gráfica guardada: {plot_path}")
    print("\nPróximo paso: python evaluate_model.py")


if __name__ == "__main__":
    main()
