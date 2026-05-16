# ============================================================
#  NORMALIZE_SAMPLES.PY
#  Asegura que todas las muestras tengan exactamente
#  MAX_LENGTH_FRAMES frames (repite o elimina frames).
# ============================================================

import os
import shutil
import cv2
import numpy as np
from tqdm import tqdm
from constants import FRAME_DIR, MAX_LENGTH_FRAMES, MIN_LENGTH_FRAMES

IMG_EXT = ".jpg"


def get_frames(sample_dir: str) -> list:
    """Devuelve lista ordenada de rutas de frames en sample_dir."""
    frames = sorted([
        os.path.join(sample_dir, f)
        for f in os.listdir(sample_dir)
        if f.endswith(IMG_EXT)
    ])
    return frames


def normalize_sample(sample_dir: str, target: int = MAX_LENGTH_FRAMES):
    """
    Normaliza una muestra a exactamente `target` frames:
    - Si tiene más:  selecciona uniformemente
    - Si tiene menos: repite frames (interpolación de índices)
    - Si tiene menos de MIN_LENGTH_FRAMES: descarta la muestra
    """
    frames = get_frames(sample_dir)
    n = len(frames)

    if n == 0:
        return "empty"
    if n < MIN_LENGTH_FRAMES:
        return "too_short"
    if n == target:
        return "ok"

    # Calcular índices objetivo
    indices = [int(round(i * (n - 1) / (target - 1))) for i in range(target)]

    # Renombrar temporalmente
    tmp_dir = sample_dir + "_tmp"
    os.makedirs(tmp_dir, exist_ok=True)

    for new_i, old_i in enumerate(indices):
        src = frames[old_i]
        dst = os.path.join(tmp_dir, f"frame_{new_i:04d}{IMG_EXT}")
        shutil.copy2(src, dst)

    # Reemplazar original
    shutil.rmtree(sample_dir)
    os.rename(tmp_dir, sample_dir)
    return "normalized"


def main():
    print("=" * 55)
    print("  NORMALIZACIÓN DE MUESTRAS — LSC")
    print(f"  Target: {MAX_LENGTH_FRAMES} frames por muestra")
    print("=" * 55)

    actions = sorted([
        d for d in os.listdir(FRAME_DIR)
        if os.path.isdir(os.path.join(FRAME_DIR, d))
    ])

    if not actions:
        print(f"❌ No hay muestras en {FRAME_DIR}")
        print("   Ejecuta primero: python extract_frames.py")
        return

    stats = {"ok": 0, "normalized": 0, "empty": 0, "too_short": 0}

    for action in tqdm(actions, desc="Señas"):
        action_dir = os.path.join(FRAME_DIR, action)
        samples = sorted([
            d for d in os.listdir(action_dir)
            if os.path.isdir(os.path.join(action_dir, d))
        ])

        for sample in samples:
            sample_dir = os.path.join(action_dir, sample)
            result = normalize_sample(sample_dir)
            stats[result] += 1

            if result in ("empty", "too_short"):
                print(f"  ⚠️  Descartada ({result}): {action}/{sample}")
                shutil.rmtree(sample_dir)

    total = stats["ok"] + stats["normalized"]
    print(f"\n✅ Muestras válidas:     {total}")
    print(f"   Ya en target:         {stats['ok']}")
    print(f"   Normalizadas:         {stats['normalized']}")
    print(f"   Descartadas vacías:   {stats['empty']}")
    print(f"   Descartadas cortas:   {stats['too_short']}")
    print(f"\nPróximo paso: python create_keypoints.py")


if __name__ == "__main__":
    main()
