"""Basira-AI — real-time Voice Activity Detection (Silero VAD).

Place next to speech_to_text.py in src/audio/.
Install: python -m pip install "silero-vad[onnx-cpu]" sounddevice numpy
Run: python -m src.audio.vad --language fr
Test state machine: python -m src.audio.vad --self-test

No fixed microphone recording duration and no Enter key required.
Audio is processed in 32 ms frames until an utterance ends.
The demo pauses microphone capture while transcribing (half-duplex).
No audio is saved to disk. Not a validated safety or wake-word system.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import time

import numpy as np

SAMPLE_RATE = 16000
FRAME_SIZE = 512
FRAME_MS = 1000 * FRAME_SIZE / SAMPLE_RATE
END_SILENCE_MS = 2000


@dataclass
class SpeechSegment:
    samples: np.ndarray
    reason: str


class SpeechSegmenter:
    """Convert per-frame speech probabilities into complete utterances."""

    def __init__(self, threshold=0.5, end_threshold=0.35,
                 start_ms=160, end_silence_ms=END_SILENCE_MS,
                 pre_roll_ms=320, max_speech_s=20):
        if not 0 <= end_threshold < threshold <= 1:
            raise ValueError("Invalid VAD thresholds")
        if min(start_ms, end_silence_ms, pre_roll_ms, max_speech_s) <= 0:
            raise ValueError("VAD durations must be positive")
        self.threshold = threshold
        self.end_threshold = end_threshold
        self.start_frames = math.ceil(start_ms / FRAME_MS)
        self.end_frames = math.ceil(end_silence_ms / FRAME_MS)
        self.pre_frames = max(self.start_frames, math.ceil(pre_roll_ms / FRAME_MS))
        self.max_frames = math.ceil(max_speech_s * 1000 / FRAME_MS)
        if self.max_frames <= self.pre_frames:
            raise ValueError("max_speech_s must exceed pre-roll")
        self.reset()

    def reset(self):
        self.pre = deque(maxlen=self.pre_frames)
        self.buffer = []
        self.active = False
        self.high_count = 0
        self.silent_count = 0

    def _finish(self, reason):
        # Keep a small silence tail, rather than all end-silence frames.
        chunks = self.buffer
        if reason == "silence":
            trim = max(0, self.silent_count - math.ceil(160 / FRAME_MS))
            if trim:
                chunks = chunks[:-trim]
        samples = np.concatenate(chunks).astype(np.float32, copy=False)
        self.reset()
        return SpeechSegment(samples=samples, reason=reason)

    def feed(self, frame, probability):
        """Return (speech_started, segment_or_None) for one 512-sample frame."""
        frame = np.asarray(frame, dtype=np.float32)
        probability = float(probability)
        if frame.shape != (FRAME_SIZE,):
            raise ValueError("Expected one mono frame of 512 samples")
        if not np.all(np.isfinite(frame)) or not 0 <= probability <= 1:
            raise ValueError("Invalid audio or probability")
        frame = frame.copy()

        if not self.active:
            self.pre.append(frame)
            self.high_count = self.high_count + 1 if probability >= self.threshold else 0
            if self.high_count < self.start_frames:
                return False, None
            # Pre-roll preserves audio before the decision, including onset.
            self.active = True
            self.buffer = list(self.pre)
            self.pre.clear()
            self.silent_count = 0
            return True, None

        self.buffer.append(frame)
        self.silent_count = self.silent_count + 1 if probability < self.end_threshold else 0
        if self.silent_count >= self.end_frames:
            return False, self._finish("silence")
        if len(self.buffer) >= self.max_frames:
            return False, self._finish("max_duration")
        return False, None


class RealTimeVAD:
    """Silero probability inference with automatic microphone endpointing."""

    def __init__(self, threshold=0.5, end_silence_ms=END_SILENCE_MS):
        import torch
        from silero_vad import load_silero_vad

        self.torch = torch
        self.model = load_silero_vad(onnx=True)
        self.segmenter = SpeechSegmenter(
            threshold=threshold,
            end_threshold=max(0.0, threshold - 0.15),
            end_silence_ms=end_silence_ms,
        )

    def listen_once(self, wait_timeout_s=30):
        """Return an utterance, or None if no speech begins before timeout."""
        import sounddevice as sd

        self.model.reset_states()
        self.segmenter.reset()
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", blocksize=FRAME_SIZE) as stream:
            print("Listening... Speak naturally.", flush=True)
            start = time.monotonic()
            while True:
                data, overflow = stream.read(FRAME_SIZE)
                if overflow:
                    raise RuntimeError("Microphone overflow; segment discarded. Retry.")
                frame = np.ascontiguousarray(data[:, 0])
                with self.torch.inference_mode():
                    prob = float(self.model(self.torch.from_numpy(frame), SAMPLE_RATE).item())
                started, segment = self.segmenter.feed(frame, prob)
                if started:
                    print("Speech detected.", flush=True)
                if segment is not None:
                    print(f"Segment ended: {segment.reason}.", flush=True)
                    return segment
                if not self.segmenter.active and time.monotonic() - start >= wait_timeout_s:
                    return None


def self_test():
    def block(p):
        return np.full(FRAME_SIZE, p, dtype=np.float32)

    s = SpeechSegmenter(start_ms=64, end_silence_ms=96, pre_roll_ms=96)
    for _ in range(4):
        assert s.feed(block(0.0), 0.01) == (False, None)
    assert s.feed(block(0.2), 0.1) == (False, None)
    assert s.feed(block(0.5), 0.9) == (False, None)
    assert s.feed(block(0.5), 0.9) == (True, None)
    assert s.feed(block(0.5), 0.9) == (False, None)
    for _ in range(2):
        assert s.feed(block(0.0), 0.01) == (False, None)
    _, segment = s.feed(block(0.0), 0.01)
    assert segment is not None and segment.reason == "silence"
    assert np.isclose(segment.samples[0], 0.2)  # pre-roll before speech
    assert segment.samples.dtype == np.float32
    assert segment.samples.ndim == 1
    assert not s.active

    # A short noise spike must not start an utterance.
    assert s.feed(block(.5), .9) == (False, None)
    assert s.feed(block(0), .01) == (False, None)
    assert not s.active

    # A bounded utterance prevents endless buffering.
    short = SpeechSegmenter(start_ms=32, pre_roll_ms=32, max_speech_s=.128)
    assert short.feed(block(.5), .9) == (True, None)
    for _ in range(2):
        assert short.feed(block(.5), .9) == (False, None)
    _, ended = short.feed(block(.5), .9)
    assert ended.reason == "max_duration"
    assert len(ended.samples) == 4 * FRAME_SIZE

    print("PASS: silence, start confirmation, pre-roll, endpoint, reset, noise spike, max duration.")


def main():
    parser = argparse.ArgumentParser(description="Basira-AI real-time VAD + STT")
    parser.add_argument("--language", default="fr", help="fr, ar, en or auto")
    parser.add_argument("--model", default="medium")
    parser.add_argument("--once", action="store_true", help="Stop after one transcription")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    if __package__:
        from .speech_to_text import SpeechToText
    else:
        from speech_to_text import SpeechToText

    print("Loading Silero VAD and Whisper...")
    vad = RealTimeVAD()
    stt = SpeechToText(model_size=args.model)
    stt.load_model()
    language = None if args.language == "auto" else args.language
    print("Ready. Press Ctrl+C to stop.")
    try:
        while True:
            try:
                segment = vad.listen_once()
            except RuntimeError as exc:
                print(str(exc))
                if args.once:
                    return
                continue
            if segment is None:
                print("No speech detected.")
                if args.once:
                    return
                continue
            if segment.reason == "max_duration":
                print("Utterance exceeded duration limit. Please repeat a shorter question.")
                if args.once:
                    return
                continue
            # External VAD has already segmented the speech.
            result = stt.transcribe(segment.samples, sample_rate=SAMPLE_RATE,
                                    language=language, vad_filter=False)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.once:
                return
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
