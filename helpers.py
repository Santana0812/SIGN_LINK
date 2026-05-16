# ============================================================
#  HELPERS.PY — Funciones auxiliares
# ============================================================

import cv2
import numpy as np
import mediapipe as mp
import os
from constants import (
    KEYPOINTS_SIZE, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE,
    COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TEXT
)

# ── MediaPipe holístico ──────────────────────────────────────
mp_holistic  = mp.solutions.holistic
mp_drawing   = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def get_holistic_model():
    """Devuelve una instancia configurada de MediaPipe Holistic."""
    return mp_holistic.Holistic(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        model_complexity=1,
    )


# ── Extracción de keypoints ──────────────────────────────────

def extract_keypoints(results) -> np.ndarray:
    """
    Extrae y concatena todos los keypoints del frame.
    Devuelve un vector 1-D de longitud KEYPOINTS_SIZE.
    Si no detecta una región, rellena con ceros.
    """
    # Cara: 468 puntos × (x, y, z)
    face = (np.array([[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark]).flatten()
            if results.face_landmarks else np.zeros(468 * 3))

    # Mano izquierda: 21 puntos × (x, y, z)
    lh = (np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten()
          if results.left_hand_landmarks else np.zeros(21 * 3))

    # Mano derecha: 21 puntos × (x, y, z)
    rh = (np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten()
          if results.right_hand_landmarks else np.zeros(21 * 3))

    # Pose: 33 puntos × (x, y, z, visibility)
    pose = (np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()
            if results.pose_landmarks else np.zeros(33 * 4))

    return np.concatenate([face, lh, rh, pose])   # → (1662,)


def mediapipe_detection(frame: np.ndarray, holistic):
    """
    Procesa un frame BGR con MediaPipe.
    Devuelve (frame_original, results).
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic.process(rgb)
    rgb.flags.writeable = True
    return frame, results


# ── Dibujo de landmarks ──────────────────────────────────────

def draw_landmarks(frame: np.ndarray, results) -> np.ndarray:
    """Dibuja todos los landmarks sobre el frame."""
    # Cara
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.face_landmarks,
            mp_holistic.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
        )
    # Pose
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=COLOR_SECONDARY, thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=COLOR_PRIMARY,   thickness=2, circle_radius=1),
        )
    # Mano izquierda
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76),  thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
        )
    # Mano derecha
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
        )
    return frame


# ── Utilidades de frames ─────────────────────────────────────

def get_actions(keypoints_dir: str) -> list:
    """Devuelve lista ordenada de señas disponibles en keypoints_dir."""
    if not os.path.isdir(keypoints_dir):
        return []
    return sorted([
        d for d in os.listdir(keypoints_dir)
        if os.path.isdir(os.path.join(keypoints_dir, d))
    ])


def draw_text_box(frame: np.ndarray, text: str,
                  pos=(10, 40), font_scale=1.2,
                  color=COLOR_TEXT, bg_color=(30, 30, 30)):
    """Dibuja texto con fondo oscuro para mejor legibilidad."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 5, y - th - 10), (x + tw + 5, y + baseline), bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    return frame


def normalize_keypoints(sequence: np.ndarray) -> np.ndarray:
    """
    Normaliza una secuencia de keypoints relativa a los hombros (pose).
    Hace el modelo más robusto a la posición del usuario en cámara.
    """
    # Índices de hombros en el vector pose (dentro del vector completo)
    # pose empieza en offset 468*3 + 21*3 + 21*3 = 1 404 + 126 = 1 530
    # hombro izq = punto 11 → 1530 + 11*4 = 1574; hombro der = punto 12 → 1578
    normalized = sequence.copy().astype(np.float32)
    for i, frame_kps in enumerate(normalized):
        lsh = frame_kps[1530 + 11*4: 1530 + 11*4 + 3]
        rsh = frame_kps[1530 + 12*4: 1530 + 12*4 + 3]
        center = (lsh + rsh) / 2.0
        # Restar el centro de los hombros a las coordenadas x,y,z de cara, manos y pose
        # (simplificado: restamos al vector completo cada 3/4 componentes)
        # Para una normalización más ligera restamos a todo el vector
        normalized[i] = frame_kps - np.tile(
            np.append(center, 0),
            KEYPOINTS_SIZE // 4 + 1
        )[:KEYPOINTS_SIZE]
    return normalized
