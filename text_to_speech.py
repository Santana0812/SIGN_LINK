# ============================================================
#  TEXT_TO_SPEECH.PY — Síntesis de voz en español
# ============================================================

import threading
import queue
from gtts import gTTS
from playsound import playsound
import tempfile
import os
from constants import TTS_LANGUAGE, TTS_SLOW


class TTSEngine:
    """
    Motor de texto a voz asíncrono.
    Usa una cola para no bloquear el hilo principal de la cámara.
    """

    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def speak(self, text: str):
        """Encola el texto para reproducirlo."""
        if text and text.strip():
            self._queue.put(text.strip())

    def _worker(self):
        while True:
            text = self._queue.get()
            try:
                self._play(text)
            except Exception as e:
                print(f"[TTS] Error: {e}")
            finally:
                self._queue.task_done()

    def _play(self, text: str):
        tts = gTTS(text=text, lang=TTS_LANGUAGE, slow=TTS_SLOW)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp_path = tmp.name
        tts.save(tmp_path)
        playsound(tmp_path)
        os.remove(tmp_path)


# Instancia global (singleton)
_tts_engine: TTSEngine | None = None


def get_tts_engine() -> TTSEngine:
    global _tts_engine
    if _tts_engine is None:
        _tts_engine = TTSEngine()
    return _tts_engine


def speak(text: str):
    """Función de conveniencia para hablar un texto."""
    get_tts_engine().speak(text)


if __name__ == "__main__":
    import time
    speak("Hola, soy el traductor de Lengua de Señas Colombiana.")
    time.sleep(4)
    speak("Estoy listo para traducir tus señas.")
    time.sleep(4)
