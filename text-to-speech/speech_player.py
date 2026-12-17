import wave
import subprocess
import tempfile
import threading
from pathlib import Path

from piper_tts import PiperVoice


class PiperTTS:

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.voice = PiperVoice.load(str(self.model_path))
        self.lock = threading.Lock()

        print("Piper TTS initialized successfully.")

    def speak(self, text):

        if not text or not text.strip():
            return

        with self.lock:

            with tempfile.NamedTemporaryFile(suffix=".wav") as temp_file:

                with wave.open(temp_file.name, "wb") as wav_file:
                    self.voice.synthesize_wav(text, wav_file)

                # Play audio using Ubuntu ALSA
                subprocess.run(
                    ["aplay", "-q", temp_file.name],
                    check=True
                )
