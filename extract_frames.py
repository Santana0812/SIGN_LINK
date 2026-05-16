# ============================================================
#  EXTRACT_FRAMES.PY
#  Extrae frames de los videos y los organiza en frame_actions/
#
#  Soporta dos estructuras de datos:
#    A) Una carpeta por seña:  data/hola/video1.mp4
#    B) Nombre descriptivo:    data/hola_1.mp4
# ============================================================

import cv2
import os
import sys
from pathlib import Path
from tqdm import tqdm
from constants import DATA_DIR, FRAME_DIR, MAX_LENGTH_FRAMES

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def detect_structure(data_dir: str):
    """
    Detecta automáticamente si los videos están en subcarpetas (A)
    o directamente en data/ con nombre descriptivo (B).
    Devuelve lista de (label, video_path).
    """
    entries = []
    root = Path(data_dir)

    # ── Estructura A: subcarpetas ────────────────────────────
    subdirs = [d for d in root.iterdir() if d.is_dir()]
    if subdirs:
        print("📂 Estructura detectada: carpetas por seña")
        for subdir in subdirs:
            label = subdir.name
            for vf in subdir.iterdir():
                if vf.suffix.lower() in VIDEO_EXTS:
                    entries.append((label, str(vf)))
        return entries

    # ── Estructura B: nombre descriptivo ────────────────────
    print("📂 Estructura detectada: nombre_descripitvo.mp4")
    for vf in root.iterdir():
        if vf.suffix.lower() in VIDEO_EXTS:
            # Separa por el último '_' seguido de número
            stem = vf.stem
            parts = stem.rsplit("_", 1)
            label = parts[0] if len(parts) == 2 and parts[1].isdigit() else stem
            entries.append((label, str(vf)))
    return entries


def extract_frames_from_video(video_path: str, output_dir: str,
                               max_frames: int = MAX_LENGTH_FRAMES) -> int:
    """
    Extrae hasta max_frames frames uniformemente distribuidos del video.
    Devuelve el número de frames extraídos.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠️  No se pudo abrir: {video_path}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return 0

    # Índices uniformemente distribuidos
    indices = set(
        int(round(i * (total - 1) / (max_frames - 1)))
        for i in range(min(max_frames, total))
    )

    os.makedirs(output_dir, exist_ok=True)
    saved = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in indices:
            out_path = os.path.join(output_dir, f"frame_{saved:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        frame_idx += 1

    cap.release()
    return saved


def main():
    print("=" * 55)
    print("  EXTRACCIÓN DE FRAMES — LSC")
    print("=" * 55)

    entries = detect_structure(DATA_DIR)
    if not entries:
        print(f"❌ No se encontraron videos en: {DATA_DIR}")
        print("   Coloca tus videos en data/  y vuelve a ejecutar.")
        sys.exit(1)

    # Agrupar por label para numerar samples
    from collections import defaultdict
    label_counter = defaultdict(int)
    label_videos  = defaultdict(list)
    for label, vpath in entries:
        label_videos[label].append(vpath)

    print(f"\n📊 Señas encontradas: {len(label_videos)}")
    for label, videos in label_videos.items():
        print(f"   {label}: {len(videos)} video(s)")

    print(f"\n⏳ Extrayendo frames (máx {MAX_LENGTH_FRAMES} por video)...\n")

    total_saved = 0
    for label, videos in tqdm(label_videos.items(), desc="Señas"):
        for vpath in videos:
            sample_id = label_counter[label]
            out_dir = os.path.join(FRAME_DIR, label, f"sample_{sample_id:04d}")
            n = extract_frames_from_video(vpath, out_dir)
            if n > 0:
                label_counter[label] += 1
                total_saved += n

    print(f"\n✅ Listo! {total_saved} frames extraídos en: {FRAME_DIR}/")
    print("\nPróximo paso: python normalize_samples.py")


if __name__ == "__main__":
    main()
