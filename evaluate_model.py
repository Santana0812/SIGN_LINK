# ============================================================
#  EVALUATE_MODEL.PY — Evaluación del modelo entrenado
# ============================================================

import os
import json
import numpy as np
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

from constants import KEYPOINTS_DIR, MODELS_DIR, MODEL_NAME, MAX_LENGTH_FRAMES, KEYPOINTS_SIZE


def load_dataset(keypoints_dir, actions):
    X, y = [], []
    for action in actions:
        action_dir = os.path.join(keypoints_dir, action)
        if not os.path.isdir(action_dir):
            continue
        for fname in os.listdir(action_dir):
            if not fname.endswith(".h5"):
                continue
            with h5py.File(os.path.join(action_dir, fname), "r") as hf:
                kps = hf["keypoints"][:]
            if kps.shape == (MAX_LENGTH_FRAMES, KEYPOINTS_SIZE):
                X.append(kps)
                y.append(action)
    return np.array(X, dtype=np.float32), np.array(y)


def main():
    print("=" * 55)
    print("  EVALUACIÓN — LSC LSTM")
    print("=" * 55)

    # Cargar metadatos
    meta_path = os.path.join(MODELS_DIR, MODEL_NAME + "_meta.json")
    if not os.path.exists(meta_path):
        print(f"❌ No se encontró: {meta_path}")
        print("   Ejecuta primero: python training_model.py")
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    actions = meta["actions"]

    # Cargar modelo
    model_path = os.path.join(MODELS_DIR, MODEL_NAME + ".keras")
    print(f"📦 Cargando modelo: {model_path}")
    model = load_model(model_path)

    # Cargar dataset completo
    X, y_raw = load_dataset(KEYPOINTS_DIR, actions)
    le = LabelEncoder()
    le.fit(actions)
    y_enc = le.transform(y_raw)

    # Predicciones
    y_pred_prob = model.predict(X, verbose=0)
    y_pred_enc  = np.argmax(y_pred_prob, axis=1)
    y_pred_lbl  = le.inverse_transform(y_pred_enc)

    # Reporte
    print("\n📊 REPORTE DE CLASIFICACIÓN\n")
    print(classification_report(y_raw, y_pred_lbl, target_names=actions))

    acc = np.mean(y_raw == y_pred_lbl)
    print(f"✅ Accuracy global: {acc:.4f} ({acc*100:.2f}%)")

    # Matriz de confusión
    cm = confusion_matrix(y_raw, y_pred_lbl, labels=actions)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(max(14, len(actions)), max(6, len(actions) // 2)))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=actions, yticklabels=actions, ax=axes[0])
    axes[0].set_title("Matriz de Confusión (conteos)")
    axes[0].set_ylabel("Real"); axes[0].set_xlabel("Predicho")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
                xticklabels=actions, yticklabels=actions, ax=axes[1])
    axes[1].set_title("Matriz de Confusión (normalizada)")
    axes[1].set_ylabel("Real"); axes[1].set_xlabel("Predicho")

    plt.tight_layout()
    out_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"\n📈 Matriz guardada: {out_path}")
    print("\nPróximo paso: python main.py")


if __name__ == "__main__":
    main()
