"""Basira-AI — Speech-to-Text module, using faster-whisper locally.

Integration input: a speech segment from the VAD, mono at 16 kHz,
as float32 samples in [-1, 1] (or signed PCM int16).
A local audio-file path can also be used.

Install: python -m pip install faster-whisper sounddevice numpy
Demo: python speech_to_text.py --mic --seconds 6 --language fr
File: python speech_to_text.py --file question.wav --language fr
Offline interface tests: python speech_to_text.py --self-test

The first real transcription downloads model weights if not cached.
No microphone recording is saved by this module.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SAMPLE_RATE = 16000


class SpeechToText:
    """Load Whisper once, then transcribe individual speech segments."""

    def __init__(self, model_size="medium", device="cpu", compute_type="int8",
                 model=None):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = model  # dependency injection for tests

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    @staticmethod
    def _empty_result():
        return {"text": "", "language": None, "segments": [], "status": "empty"}

    def transcribe(self, audio, *, sample_rate=SAMPLE_RATE, language=None,
                   vad_filter=False):
        """Return JSON-ready text; external VAD owns speech segmentation.

        File paths are decoded by faster-whisper. For arrays, the caller
        must provide a mono waveform sampled at 16 kHz.
        Set language='fr', 'ar', 'en' or None for automatic detection.
        """
        if isinstance(audio, (str, Path)):
            path = Path(audio)
            if not path.is_file():
                raise FileNotFoundError(f"Audio file not found: {path}")
            source = str(path)
        else:
            if sample_rate != SAMPLE_RATE:
                raise ValueError("Waveform must be sampled at 16000 Hz")
            source = np.asarray(audio)
            if source.ndim == 2 and source.shape[1] == 1:
                source = source[:, 0]
            if source.ndim != 1:
                raise ValueError("Waveform must be mono")
            if source.size == 0:
                return self._empty_result()
            if source.dtype == np.int16:
                source = source.astype(np.float32) / 32768.0
            elif np.issubdtype(source.dtype, np.floating):
                source = source.astype(np.float32)
            else:
                raise ValueError("Use float32 audio in [-1, 1] or PCM int16")
            if not np.all(np.isfinite(source)) or np.max(np.abs(source)) > 1.0:
                raise ValueError("Audio must contain finite samples in [-1, 1]")
            if not np.any(source):
                return self._empty_result()
            source = np.ascontiguousarray(source)

        segments, info = self._get_model().transcribe(
            source,
            task="transcribe",
            language=language,
            beam_size=5,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )
        # faster-whisper returns a generator: consume it for actual inference.
        items = [
            {"start": round(float(s.start), 3),
             "end": round(float(s.end), 3),
             "text": s.text.strip()}
            for s in segments if s.text.strip()
        ]
        text = " ".join(s["text"] for s in items)
        if not text:
            return self._empty_result()
        return {
            "text": text,
            "language": info.language,
            "segments": items,
            "status": "ok",
        }


def record_microphone(seconds=6):
    """Manual fixed-duration microphone recording, only for standalone demo."""
    if not np.isfinite(seconds) or not 0 < seconds <= 60:
        raise ValueError("Recording duration must be between 0 and 60 seconds")
    import sounddevice as sd

    print(f"Recording for {seconds:g} seconds. Speak now...")
    audio = sd.rec(
        int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
        channels=1, dtype="float32",
    )
    sd.wait()
    print("Recording finished.")
    return audio[:, 0]


def self_test():
    """Test interface and serialization without downloading Whisper weights."""
    class FakeWhisper:
        def transcribe(self, audio, **kwargs):
            assert audio.dtype == np.float32
            assert kwargs["task"] == "transcribe"
            assert kwargs["language"] == "fr"
            assert kwargs["vad_filter"] is False
            return iter([
                SimpleNamespace(start=0.0, end=1.0, text=" Où est la chaise ? "),
            ]), SimpleNamespace(language="fr")

    stt = SpeechToText(model=FakeWhisper())
    pcm = np.full(16000, 1024, dtype=np.int16)
    result = stt.transcribe(pcm, language="fr")
    assert result["text"] == "Où est la chaise ?"
    assert result["status"] == "ok" and result["language"] == "fr"
    assert stt.transcribe(np.zeros(16000, dtype=np.float32))["status"] == "empty"
    assert stt.transcribe(np.array([], dtype=np.float32))["status"] == "empty"
    for audio, rate in [(pcm, 8000), (np.ones((4, 2), dtype=np.float32), 16000)]:
        try:
            stt.transcribe(audio, sample_rate=rate)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid audio should be rejected")
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    print("PASS: PCM conversion, mocked transcription, empty audio, input validation and JSON.")


def main():
    parser = argparse.ArgumentParser(description="Basira-AI Speech-to-Text")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mic", action="store_true", help="Record one question")
    source.add_argument("--file", type=Path, help="Transcribe an existing audio file")
    source.add_argument("--self-test", action="store_true", help="No model or microphone needed")
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--language", default="auto", help="fr, ar, en or auto")
    parser.add_argument("--model", default="medium")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    stt = SpeechToText(model_size=args.model)
    # Load before recording to avoid a model download interrupting the demo.
    print("Loading Whisper model...")
    stt._get_model()
    if args.mic:
        input("Press Enter when ready to record.")
        audio = record_microphone(args.seconds)
    else:
        audio = args.file
    language = None if args.language == "auto" else args.language
    # Demo only: built-in VAD helps skip silence. In the team pipeline,
    # the external VAD supplies the segments, so its default is False.
    result = stt.transcribe(audio, language=language, vad_filter=True)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
