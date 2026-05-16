# ============================================================
#  CREATE_KEYPOINTS.PY
#  Procesa cada frame con MediaPipe Holistic y guarda
#  los keypoints como archivos .h5 por seña.
# ============================================================

import cv2
import numpy as np
import h5py
import os
from tqdm import tqdm

from constants import FRAME_DIR, KEYPOINTS_DIR, MAX_LENGTH_FRAMES, KEYPOINTS_SIZE
from helpers import get_holistic_model, mediapipe_detection, extract_keypoints


def process_sample(sample_dir: str, holistic) -> np.ndarray:
    """
    Procesa todos los frames de una muestra y devuelve
    una matriz (MAX_LENGTH_FRAMES, KEYPOINTS_SIZE).
    """
    frames = sorted([
        f for f in os.listdir(sample_dir)
        if f.endswith(".jpg")
    ])

    sequence = []
    for fname in frames:
        img = cv2.imread(os.path.join(sample_dir, fname))
        if img is None:
            sequence.append(np.zeros(KEYPOINTS_SIZE))
            continue
        _, results = mediapipe_detection(img, holistic)
        kps = extract_keypoints(results)
        sequence.append(kps)

    # Asegurar longitud exacta (por si acaso)
    while len(sequence) < MAX_LENGTH_FRAMES:
        sequence.append(np.zeros(KEYPOINTS_SIZE))
    sequence = sequence[:MAX_LENGTH_FRAMES]

    return np.array(sequence, dtype=np.float32)


def main():
    print("=" * 55)
    print("  CREACIÓN DE KEYPOINTS — LSC")
    print("=" * 55)

    actions = sorted([
        d for d in os.listdir(FRAME_DIR)
        if os.path.isdir(os.path.join(FRAME_DIR, d))
    ])

    if not actions:
        print(f"❌ No hay acciones en {FRAME_DIR}")
        return

    print(f"📊 Señas a procesar: {len(actions)}")
    os.makedirs(KEYPOINTS_DIR, exist_ok=True)

    with get_holistic_model() as holistic:
        for action in tqdm(actions, desc="Señas"):
            action_dir = os.path.join(FRAME_DIR, action)
            kp_action_dir = os.path.join(KEYPOINTS_DIR, action)
            os.makedirs(kp_action_dir, exist_ok=True)

            samples = sorted([
                d for d in os.listdir(action_dir)
                if os.path.isdir(os.path.join(action_dir, d))
            ])

            for sample in tqdm(samples, desc=f"  {action}", leave=False):
                sample_dir = os.path.join(action_dir, sample)
                sequence = process_sample(sample_dir, holistic)

                out_path = os.path.join(kp_action_dir, f"{sample}.h5")
                with h5py.File(out_path, "w") as hf:
                    hf.create_dataset("keypoints", data=sequence,
                                      compression="gzip", compression_opts=4)

    # Resumen
    total = 0
    for action in actions:
        kp_dir = os.path.join(KEYPOINTS_DIR, action)
        n = len([f for f in os.listdir(kp_dir) if f.endswith(".h5")])
        print(f"   {action}: {n} muestras")
        total += n

    print(f"\n✅ Total keypoints generados: {total}")
    print(f"   Guardados en: {KEYPOINTS_DIR}/")
    print(f"\nPróximo paso: python training_model.py")


if __name__ == "__main__":
    main()
