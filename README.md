# 🤟 Traductor LSC — Lengua de Señas Colombiana
**Red neuronal LSTM + MediaPipe + GPU CUDA**

---

## 📁 Estructura del proyecto

```
lsc_lstm/
├── data/                    ← TUS VIDEOS aquí (ver instrucciones abajo)
├── frame_actions/           ← Frames extraídos (generado automáticamente)
├── keypoints/               ← Archivos .h5 con keypoints (generado)
├── models/                  ← Modelo entrenado y gráficas (generado)
│
├── constants.py             ← ⚙️  Configuración central (editar aquí)
├── helpers.py               ← Funciones auxiliares (MediaPipe, dibujo)
├── model.py                 ← Arquitectura LSTM bidireccional
│
├── extract_frames.py        ← PASO 1: Extrae frames de los videos
├── normalize_samples.py     ← PASO 2: Normaliza a N frames por muestra
├── create_keypoints.py      ← PASO 3: Genera keypoints con MediaPipe
├── training_model.py        ← PASO 4: Entrena la red neuronal
├── evaluate_model.py        ← PASO 5: Evalúa con matriz de confusión
├── main.py                  ← PASO 6: Traductor en tiempo real (GUI)
│
├── text_to_speech.py        ← Motor TTS asíncrono (español)
└── requirements.txt
```

---

## ⚙️ Instalación

### 1. Crear entorno virtual
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. TensorFlow con GPU (CUDA)
```bash
pip install tensorflow[and-cuda]
# Verifica GPU:
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 📂 Organizar tus videos

Coloca tus videos en la carpeta `data/` de **cualquiera de estas dos formas**:

### Opción A — Subcarpeta por seña ✅ (recomendada)
```
data/
├── hola/
│   ├── video1.mp4
│   └── video2.mp4
├── gracias/
│   └── video1.mp4
└── buenos_dias/
    ├── muestra1.avi
    └── muestra2.mp4
```

### Opción B — Nombre descriptivo
```
data/
├── hola_1.mp4
├── hola_2.mp4
├── gracias_1.mp4
└── buenos_dias_1.mp4
```

---

## 🚀 Pipeline de ejecución

```bash
# Paso 1: Extraer frames de los videos
python extract_frames.py

# Paso 2: Normalizar a MAX_LENGTH_FRAMES frames por muestra
python normalize_samples.py

# Paso 3: Crear keypoints con MediaPipe Holistic
python create_keypoints.py

# Paso 4: Entrenar el modelo LSTM
python training_model.py

# Paso 5: Evaluar el modelo (matriz de confusión + reporte)
python evaluate_model.py

# Paso 6: ¡Usar el traductor en tiempo real!
python main.py
```

---

## ⚙️ Parámetros ajustables (`constants.py`)

| Parámetro | Valor por defecto | Descripción |
|---|---|---|
| `MAX_LENGTH_FRAMES` | 15 | Frames por muestra |
| `EPOCHS` | 200 | Épocas de entrenamiento |
| `BATCH_SIZE` | 32 | Tamaño de lote |
| `CONFIDENCE_THRESHOLD` | 0.80 | Confianza mínima para mostrar seña |
| `THRESHOLD_FRAMES` | 3 | Frames consecutivos antes de confirmar |
| `MIN_DETECTION_CONFIDENCE` | 0.7 | MediaPipe: detección |
| `MIN_TRACKING_CONFIDENCE` | 0.5 | MediaPipe: tracking |

---

## 💡 Consejos

- **Mínimo recomendado:** 20-30 videos por seña para buena generalización.
- **Calidad de videos:** buena iluminación, fondo neutro, manos visibles.
- **GPU:** el entrenamiento con CUDA es ~10x más rápido que CPU.
- Si el modelo confunde señas similares, aumenta `MAX_LENGTH_FRAMES` a 20-30.
- Si la detección en tiempo real es lenta, reduce `model_complexity` en `helpers.py` (0, 1 o 2).

---

## 🧠 Arquitectura del modelo

```
Entrada → (15, 1662)
    ↓
Bidirectional LSTM (128) + BatchNorm + Dropout(0.3)
    ↓
Bidirectional LSTM (128) + BatchNorm + Dropout(0.3)
    ↓
Bidirectional LSTM (64)  + BatchNorm + Dropout(0.3)
    ↓
Dense(128, relu) + Dropout(0.4)
    ↓
Dense(64, relu)
    ↓
Dense(N_señas, softmax)
```

El vector de keypoints por frame (1 662) incluye:
- 468 puntos de cara × 3 = 1 404
- 21 puntos mano izq × 3 = 63
- 21 puntos mano der × 3 = 63
- 33 puntos de pose × 4 = 132

---

## 🗣️ Texto a voz

El sistema usa **gTTS** (Google Text-to-Speech) en español. Se activa automáticamente al detectar una seña con alta confianza. Puedes activarlo/desactivarlo en la GUI con el botón **Voz ON/OFF**.

---

Desarrollado para LSC 🇨🇴 | Basado en el proyecto [ronvidev/modelo_lstm_lsp](https://github.com/ronvidev/modelo_lstm_lsp)
