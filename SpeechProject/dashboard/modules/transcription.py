"""Local, CPU-compatible speech transcription for dashboard recordings."""

from functools import lru_cache
from fractions import Fraction
from io import BytesIO

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MODEL_NAME = "base.en"


class TranscriptionError(RuntimeError):
    """Raised when local speech transcription cannot return recognized text."""


@lru_cache(maxsize=1)
def _load_model():
    try:
        from faster_whisper import WhisperModel

        return WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    except Exception as exc:
        raise TranscriptionError(
            "Could not load the local Faster-Whisper base.en model. Check that "
            "the package is installed and the model has been downloaded."
        ) from exc


def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe WAV bytes locally; audio is never sent to a hosted API."""
    if not audio_bytes:
        raise TranscriptionError("The recording is empty; there is no audio to transcribe.")

    try:
        samples, sample_rate = sf.read(
            BytesIO(audio_bytes),
            dtype="float32",
            always_2d=True,
        )
        if sample_rate <= 0 or samples.size == 0 or not np.isfinite(samples).all():
            raise TranscriptionError("The recording has no valid audio samples to transcribe.")
        mono = samples.mean(axis=1)
        if sample_rate != 16_000:
            ratio = Fraction(16_000, int(sample_rate))
            mono = resample_poly(
                mono,
                up=ratio.numerator,
                down=ratio.denominator,
            ).astype(np.float32, copy=False)

        model = _load_model()
        segments, _info = model.transcribe(
            mono,
            language="en",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
    except TranscriptionError:
        raise
    except Exception as exc:
        raise TranscriptionError(
            "Local transcription failed while decoding or recognizing this audio. "
            "The audio analysis and classifier can still be used."
        ) from exc

    if not transcript:
        raise TranscriptionError(
            "No speech was recognized in this recording. Audio analysis is still available."
        )
    return transcript
