# ============================================================
#  CONSTANTS.PY — Configuración central del proyecto LSC
# ============================================================

import os

# ── Rutas principales ────────────────────────────────────────
ROOT_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(ROOT_DIR, "data")          # videos originales
FRAME_DIR       = os.path.join(ROOT_DIR, "frame_actions") # frames extraídos
KEYPOINTS_DIR   = os.path.join(ROOT_DIR, "keypoints")     # archivos .h5
MODELS_DIR      = os.path.join(ROOT_DIR, "models")        # modelos entrenados

# ── Parámetros de captura / normalización ───────────────────
FRAME_ACTIONS_PATH = FRAME_DIR
MAX_LENGTH_FRAMES  = 15   # frames por muestra (normalización)
MIN_LENGTH_FRAMES  = 5    # mínimo para descartar muestras vacías

# ── Parámetros del modelo ────────────────────────────────────
MODEL_NAME   = "lsc_lstm_model"
EPOCHS       = 200
BATCH_SIZE   = 32

# Tamaño del vector de keypoints por frame:
#   468 puntos de cara  × 3 coords = 1 404
#   21  puntos mano izq × 3 coords =    63
#   21  puntos mano der × 3 coords =    63
#   33  puntos pose     × 4 coords =   132  (x,y,z,visibility)
#   TOTAL                          = 1 662
KEYPOINTS_SIZE = 1662

# ── Parámetros de detección en tiempo real ───────────────────
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE  = 0.5

# Número de frames consecutivos con la misma predicción
# antes de mostrar el resultado
THRESHOLD_FRAMES = 3
CONFIDENCE_THRESHOLD = 0.80   # confianza mínima para mostrar seña

# ── Texto a voz ──────────────────────────────────────────────
TTS_LANGUAGE = "es"   # español Colombia
TTS_SLOW     = False

# ── Colores para visualización (BGR) ────────────────────────
COLOR_PRIMARY   = (0, 255, 128)   # verde neón
COLOR_SECONDARY = (255, 128, 0)   # naranja
COLOR_TEXT      = (255, 255, 255) # blanco
COLOR_BG        = (30, 30, 30)    # gris oscuro

# Crear carpetas si no existen
for _d in [DATA_DIR, FRAME_DIR, KEYPOINTS_DIR, MODELS_DIR]:
    os.makedirs(_d, exist_ok=True)
