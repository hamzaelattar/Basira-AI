from io import BytesIO
from pathlib import Path
import wave


class PiperTTS:
    def __init__(self, model_path):
        from piper_tts import PiperVoice

        path = Path(model_path)
        if not path.is_file() or not path.with_suffix(path.suffix + ".json").is_file():
            raise FileNotFoundError(f"Voix Piper introuvable : {path} et {path.name}.json")
        self.voice = PiperVoice.load(path)

    def synthesize(self, text) -> bytes:
        if not text.strip():
            return b""
        audio = BytesIO()
        with wave.open(audio, "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file)
        return audio.getvalue()

    def speak(self, text):
        audio = self.synthesize(text)
        if not audio:
            return
        import sounddevice as sd

        with wave.open(BytesIO(audio), "rb") as wav_file:
            with sd.RawOutputStream(
                samplerate=wav_file.getframerate(), channels=wav_file.getnchannels(),
                dtype="int16",
            ) as stream:
                while data := wav_file.readframes(4096):
                    stream.write(data)
