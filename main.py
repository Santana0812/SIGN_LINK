# ============================================================
#  MAIN.PY — Traductor LSC en tiempo real
#  GUI con tkinter + OpenCV + MediaPipe + LSTM
# ============================================================

import os
import json
import threading
import queue
import time
import collections

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, font as tkfont
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

from constants import (
    MODELS_DIR, MODEL_NAME, MAX_LENGTH_FRAMES, KEYPOINTS_SIZE,
    THRESHOLD_FRAMES, CONFIDENCE_THRESHOLD,
    COLOR_PRIMARY, COLOR_TEXT
)
from helpers import get_holistic_model, mediapipe_detection, extract_keypoints, draw_landmarks
from text_to_speech import speak


# ════════════════════════════════════════════════════════════
#  PREDICTOR — hilo separado para no bloquear la cámara
# ════════════════════════════════════════════════════════════

class Predictor:
    def __init__(self, model, actions: list):
        self.model   = model
        self.actions = actions
        self._in_q   = queue.Queue(maxsize=2)
        self._out_q  = queue.Queue(maxsize=2)
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def submit(self, sequence: np.ndarray):
        if not self._in_q.full():
            self._in_q.put_nowait(sequence)

    def get_result(self):
        try:
            return self._out_q.get_nowait()
        except queue.Empty:
            return None

    def _run(self):
        while True:
            seq = self._in_q.get()
            inp = np.expand_dims(seq, axis=0)
            probs = self.model.predict(inp, verbose=0)[0]
            idx   = int(np.argmax(probs))
            conf  = float(probs[idx])
            label = self.actions[idx] if conf >= CONFIDENCE_THRESHOLD else ""
            self._out_q.put((label, conf, probs))


# ════════════════════════════════════════════════════════════
#  APP PRINCIPAL
# ════════════════════════════════════════════════════════════

class LSCApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Traductor LSC — Lengua de Señas Colombiana")
        root.configure(bg="#1e1e2e")
        root.resizable(False, False)

        # ── Cargar modelo ────────────────────────────────────
        model_path = os.path.join(MODELS_DIR, MODEL_NAME + ".keras")
        meta_path  = os.path.join(MODELS_DIR, MODEL_NAME + "_meta.json")

        if not os.path.exists(model_path):
            self._show_error(f"Modelo no encontrado:\n{model_path}\n\nEjecuta primero: python training_model.py")
            return

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.actions = meta["actions"]
        self.model   = load_model(model_path)
        self.predictor = Predictor(self.model, self.actions)

        # ── Estado ───────────────────────────────────────────
        self.sequence:       list  = []
        self.sentence:       list  = []
        self.last_label:     str   = ""
        self.label_counter:  int   = 0
        self.running:        bool  = True
        self.tts_enabled:    bool  = True
        self.last_spoken:    str   = ""

        # ── Construir UI ─────────────────────────────────────
        self._build_ui()

        # ── Cámara + MediaPipe ────────────────────────────────
        self.cap      = cv2.VideoCapture(0)
        self.holistic = get_holistic_model()

        self._update_frame()

    # ── Construcción de la interfaz ───────────────────────────

    def _build_ui(self):
        BG  = "#1e1e2e"
        FG  = "#cdd6f4"
        ACC = "#89b4fa"
        PAD = 10

        # Título
        title_font = tkfont.Font(family="Segoe UI", size=16, weight="bold")
        tk.Label(self.root, text="🤟 Traductor LSC", bg=BG, fg=ACC,
                 font=title_font).pack(pady=(PAD, 0))

        # Frame principal: cámara izquierda, panel derecho
        main = tk.Frame(self.root, bg=BG)
        main.pack(padx=PAD, pady=PAD)

        # ── Vista de cámara ──────────────────────────────────
        self.cam_label = tk.Label(main, bg=BG)
        self.cam_label.grid(row=0, column=0, padx=(0, PAD))

        # ── Panel derecho ────────────────────────────────────
        panel = tk.Frame(main, bg=BG, width=280)
        panel.grid(row=0, column=1, sticky="nsew")

        # Seña detectada
        tk.Label(panel, text="Seña detectada:", bg=BG, fg=FG,
                 font=("Segoe UI", 10)).pack(anchor="w")
        self.lbl_sign = tk.Label(panel, text="—", bg="#313244", fg=ACC,
                                  font=("Segoe UI", 22, "bold"),
                                  width=14, anchor="center", relief="flat")
        self.lbl_sign.pack(fill="x", pady=(2, PAD))

        # Confianza
        tk.Label(panel, text="Confianza:", bg=BG, fg=FG,
                 font=("Segoe UI", 10)).pack(anchor="w")
        self.conf_bar = ttk.Progressbar(panel, length=260, maximum=100)
        self.conf_bar.pack(fill="x", pady=(2, PAD))
        self.lbl_conf = tk.Label(panel, text="0%", bg=BG, fg=FG,
                                  font=("Segoe UI", 9))
        self.lbl_conf.pack()

        # Buffer de señas
        tk.Label(panel, text="Buffer (señas detectadas):", bg=BG, fg=FG,
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(PAD, 0))
        self.lbl_sentence = tk.Label(panel, text="", bg="#313244", fg=FG,
                                      font=("Segoe UI", 11),
                                      wraplength=260, justify="left",
                                      width=22, anchor="w", relief="flat")
        self.lbl_sentence.pack(fill="x", pady=(2, PAD))

        # Botones
        btn_cfg = dict(bg="#45475a", fg=FG, relief="flat",
                       font=("Segoe UI", 10), cursor="hand2", padx=8, pady=4)
        btn_row = tk.Frame(panel, bg=BG)
        btn_row.pack(fill="x", pady=(PAD, 0))

        tk.Button(btn_row, text="🗑 Limpiar", command=self._clear_sentence,
                  **btn_cfg).pack(side="left", expand=True, fill="x", padx=2)

        self.tts_btn = tk.Button(btn_row, text="🔊 Voz ON",
                                  command=self._toggle_tts, **btn_cfg)
        self.tts_btn.pack(side="left", expand=True, fill="x", padx=2)

        tk.Button(panel, text="⏹ Salir", command=self._quit,
                  bg="#f38ba8", fg="#1e1e2e",
                  relief="flat", font=("Segoe UI", 10, "bold"),
                  cursor="hand2", pady=4).pack(fill="x", pady=(PAD, 0))

        # Señas disponibles
        tk.Label(panel, text=f"Señas disponibles ({len(self.actions)}):",
                 bg=BG, fg=FG, font=("Segoe UI", 9)).pack(anchor="w", pady=(PAD, 0))
        actions_str = "  •  ".join(self.actions)
        tk.Label(panel, text=actions_str, bg=BG, fg="#6c7086",
                 font=("Segoe UI", 8), wraplength=260, justify="left").pack(anchor="w")

    # ── Loop principal de la cámara ───────────────────────────

    def _update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(30, self._update_frame)
            return

        frame = cv2.flip(frame, 1)
        frame, results = mediapipe_detection(frame, self.holistic)
        draw_landmarks(frame, results)

        # Acumular keypoints
        kps = extract_keypoints(results)
        self.sequence.append(kps)
        self.sequence = self.sequence[-MAX_LENGTH_FRAMES:]

        # Enviar a predictor cuando la secuencia esté completa
        if len(self.sequence) == MAX_LENGTH_FRAMES:
            self.predictor.submit(np.array(self.sequence, dtype=np.float32))

        # Obtener resultado del predictor
        result = self.predictor.get_result()
        if result:
            label, conf, probs = result
            self._process_prediction(label, conf)

            # HUD en el frame
            if label:
                cv2.putText(frame, f"{label} ({conf*100:.0f}%)",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            COLOR_PRIMARY, 2, cv2.LINE_AA)

        # Mostrar buffer en frame
        sentence_text = " | ".join(self.sentence[-5:])
        cv2.putText(frame, sentence_text,
                    (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    COLOR_TEXT, 1, cv2.LINE_AA)

        # Convertir para tkinter
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.cam_label.configure(image=img)
        self.cam_label.image = img

        self.root.after(15, self._update_frame)

    def _process_prediction(self, label: str, conf: float):
        # Actualizar barra de confianza
        self.conf_bar["value"] = conf * 100
        self.lbl_conf.configure(text=f"{conf*100:.1f}%")

        if not label:
            self.lbl_sign.configure(text="—")
            self.label_counter = 0
            return

        self.lbl_sign.configure(text=label)

        # Confirmar seña tras THRESHOLD_FRAMES predicciones consecutivas
        if label == self.last_label:
            self.label_counter += 1
        else:
            self.last_label  = label
            self.label_counter = 1

        if self.label_counter == THRESHOLD_FRAMES:
            # Evitar repeticiones inmediatas
            if not self.sentence or self.sentence[-1] != label:
                self.sentence.append(label)
                self.sentence = self.sentence[-8:]
                self.lbl_sentence.configure(text=" | ".join(self.sentence))

                # TTS
                if self.tts_enabled and label != self.last_spoken:
                    speak(label)
                    self.last_spoken = label

    def _clear_sentence(self):
        self.sentence = []
        self.lbl_sentence.configure(text="")
        self.last_spoken = ""

    def _toggle_tts(self):
        self.tts_enabled = not self.tts_enabled
        self.tts_btn.configure(
            text="🔊 Voz ON" if self.tts_enabled else "🔇 Voz OFF"
        )

    def _quit(self):
        self.running = False
        self.cap.release()
        self.holistic.close()
        self.root.destroy()

    def _show_error(self, msg: str):
        tk.Label(self.root, text="❌ Error", fg="red",
                 bg="#1e1e2e", font=("Segoe UI", 16, "bold")).pack(pady=20)
        tk.Label(self.root, text=msg, fg="white",
                 bg="#1e1e2e", wraplength=400,
                 font=("Segoe UI", 11)).pack(padx=20)


# ════════════════════════════════════════════════════════════

def main():
    root = tk.Tk()
    app  = LSCApp(root)
    root.protocol("WM_DELETE_WINDOW", app._quit)
    root.mainloop()


if __name__ == "__main__":
    main()
