from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from math import isfinite
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import hilbert, resample_poly

from modules.config import (
    DCT_NUM,
    FEATURES_DIR,
    NUM_R_FORM,
    SPEC_STRIDES,
    SPEC_WINDOW_SECS,
    TRAINING_SAMPLE_RATE,
)

MICROPHONE_MIN_SECONDS = 20.0
MICROPHONE_MAX_SECONDS = 60.0


if str(FEATURES_DIR) not in sys.path:
    sys.path.insert(0, str(FEATURES_DIR))

from get_am_fm_spectrogram_feats import extract_features_spectrogram_from_specs
from module_F0 import f0estimate_rapt
from module_spectrogram import get_AM_spectrogram, spectrogramarray
from rfa_single_conf import fmspecfreqmax, fmspecfreqmin, spectrumpower


@dataclass(frozen=True)
class AudioMetadata:
    duration_seconds: float
    original_sample_rate: int
    sample_rate: int
    channels: int
    peak_level: float
    rms_level: float
    clipped_fraction: float
    near_silent_fraction: float


@dataclass(frozen=True)
class AudioAnalysis:
    metadata: AudioMetadata
    waveform_time: np.ndarray
    waveform: np.ndarray
    envelope_time: np.ndarray
    envelope: np.ndarray
    f0_time: np.ndarray
    f0_hz: np.ndarray
    am_magnitude: np.ndarray
    am_frequency: np.ndarray
    fm_magnitude: np.ndarray
    fm_frequency: np.ndarray
    features: pd.Series
    segment_count: int


def parse_intervals(value: str) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            continue
        pieces = text.split("-")
        if len(pieces) != 2:
            raise ValueError(
                "Enter intervals as start-end seconds separated by commas, "
                "for example: 1.2-4.8, 8.1-12.0."
            )
        try:
            start, end = (float(piece.strip()) for piece in pieces)
        except ValueError as exc:
            raise ValueError(f"Invalid speech interval: {text}") from exc
        intervals.append((start, end))
    return intervals


def _read_wav(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    if not audio_bytes:
        raise ValueError("The uploaded WAV file is empty.")
    try:
        samples, sample_rate = sf.read(
            BytesIO(audio_bytes),
            dtype="float32",
            always_2d=True,
        )
    except (RuntimeError, OSError) as exc:
        raise ValueError(
            "Could not decode this audio as WAV. Upload an uncompressed WAV file."
        ) from exc
    if sample_rate <= 0 or samples.size == 0:
        raise ValueError("The WAV file has no readable audio samples.")
    if not np.isfinite(samples).all():
        raise ValueError("The WAV file contains invalid numeric audio samples.")
    return samples, int(sample_rate)


def _resample_for_training(
    samples: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    if sample_rate == TRAINING_SAMPLE_RATE:
        return samples
    ratio = Fraction(TRAINING_SAMPLE_RATE, sample_rate)
    return resample_poly(
        samples,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=0,
    ).astype(np.float32, copy=False)


def _concatenate_intervals(
    samples: np.ndarray,
    sample_rate: int,
    intervals: list[tuple[float, float]],
) -> np.ndarray:
    duration = samples.shape[0] / sample_rate
    if not intervals:
        raise ValueError(
            "Mark the upload as participant-only or enter at least one participant "
            "speech interval."
        )

    ordered = sorted(intervals, key=lambda interval: interval[0])
    previous_end = -1.0
    segments = []
    for start, end in ordered:
        if not isfinite(start) or not isfinite(end):
            raise ValueError("Speech interval values must be finite numbers.")
        if start < 0 or end <= start or end > duration:
            raise ValueError(
                f"Interval {start:g}-{end:g}s must be inside the "
                f"0-{duration:.2f}s recording and have positive length."
            )
        if start < previous_end:
            raise ValueError("Speech intervals must not overlap.")
        first = int(round(start * sample_rate))
        last = min(int(round(end * sample_rate)), samples.shape[0])
        if last <= first:
            raise ValueError(f"Interval {start:g}-{end:g}s contains no samples.")
        segments.append(samples[first:last])
        previous_end = end

    combined = np.concatenate(segments, axis=0)
    if combined.size == 0:
        raise ValueError("The selected speech intervals contain no audio.")
    return combined


def _quality_metadata(
    samples: np.ndarray,
    original_sample_rate: int,
    sample_rate: int,
) -> AudioMetadata:
    duration = samples.shape[0] / sample_rate
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    return AudioMetadata(
        duration_seconds=duration,
        original_sample_rate=original_sample_rate,
        sample_rate=sample_rate,
        channels=samples.shape[1],
        peak_level=peak,
        rms_level=rms,
        clipped_fraction=float(np.mean(np.abs(samples) >= 0.999)),
        near_silent_fraction=float(np.mean(np.abs(samples) < 1e-4)),
    )


def analyze_wav(
    audio_bytes: bytes,
    *,
    participant_only: bool,
    intervals: list[tuple[float, float]] | None = None,
) -> AudioAnalysis:
    original_samples, original_sample_rate = _read_wav(audio_bytes)
    samples = _resample_for_training(original_samples, original_sample_rate)
    if participant_only:
        selected_intervals = [(0.0, samples.shape[0] / TRAINING_SAMPLE_RATE)]
    else:
        selected_intervals = intervals or []
    participant_samples = _concatenate_intervals(
        samples,
        TRAINING_SAMPLE_RATE,
        selected_intervals,
    )
    metadata = _quality_metadata(
        participant_samples,
        original_sample_rate,
        TRAINING_SAMPLE_RATE,
    )
    if metadata.duration_seconds <= 6.0:
        raise ValueError(
            "Selected speech must be longer than 6 seconds for the current "
            "5-second/200-stride RFA calculation."
        )
    if metadata.peak_level <= 1e-8:
        raise ValueError("Selected speech is silent; no RFA features can be computed.")

    channel = (
        participant_samples[:, 1]
        if participant_samples.shape[1] > 1
        else participant_samples[:, 0]
    )
    channel_peak = float(np.max(np.abs(channel)))
    if channel_peak <= 1e-8:
        raise ValueError("Selected AM channel is silent; no RFA features can be computed.")
    normalized = channel / channel_peak
    envelope = np.abs(hilbert(normalized))
    envelope = median_filter(envelope, size=501, mode="nearest")
    envelope_peak = float(np.max(envelope))
    if envelope_peak > 0:
        envelope = envelope / envelope_peak

    pcm = np.clip(
        np.rint(participant_samples * 32768.0),
        -32768,
        32767,
    ).astype(np.int16)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temporary_path = Path(temp_file.name)
        sf.write(
            temporary_path,
            pcm,
            TRAINING_SAMPLE_RATE,
            subtype="PCM_16",
        )

        am_magnitude, am_frequency = get_AM_spectrogram(
            temporary_path,
            SPEC_WINDOW_SECS,
            SPEC_STRIDES,
        )
        f0_hz, frame_rate, _ = f0estimate_rapt(
            str(temporary_path),
            16_000,
        )
        f0_hz = median_filter(f0_hz, size=101, mode="nearest")
        # Reuse the exact filtered F0 track for its RFA spectrum and contour.
        fm_magnitude, fm_frequency = spectrogramarray(
            f0_hz,
            frame_rate,
            fmspecfreqmin,
            fmspecfreqmax,
            spectrumpower,
            SPEC_WINDOW_SECS,
            SPEC_STRIDES,
        )
        features = extract_features_spectrogram_from_specs(
            am_magnitude,
            am_frequency,
            fm_magnitude,
            fm_frequency,
            DCT_NUM,
            NUM_R_FORM,
        )
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass

    feature_names = list(features.index)
    if len(feature_names) != 40 or not np.isfinite(features.to_numpy()).all():
        raise ValueError(
            "The RFA extractor did not return 40 finite features; prediction "
            "and display have been disabled for this recording."
        )

    point_stride = max(1, int(np.ceil(participant_samples.shape[0] / 5000)))
    waveform_samples = participant_samples[::point_stride, 0]
    waveform_time = (
        np.arange(waveform_samples.shape[0]) * point_stride / TRAINING_SAMPLE_RATE
    )
    envelope_samples = envelope[::point_stride]
    envelope_time = np.arange(envelope_samples.shape[0]) * point_stride / TRAINING_SAMPLE_RATE
    f0_time = np.arange(f0_hz.shape[0]) / float(frame_rate)
    f0_hz = np.asarray(f0_hz, dtype=np.float64)
    f0_hz[f0_hz <= 0] = np.nan

    return AudioAnalysis(
        metadata=metadata,
        waveform_time=waveform_time,
        waveform=waveform_samples,
        envelope_time=envelope_time,
        envelope=envelope_samples,
        f0_time=f0_time,
        f0_hz=f0_hz,
        am_magnitude=np.asarray(am_magnitude),
        am_frequency=np.asarray(am_frequency[0]),
        fm_magnitude=np.asarray(fm_magnitude),
        fm_frequency=np.asarray(fm_frequency[0]),
        features=features,
        segment_count=len(selected_intervals),
    )


def analyze_microphone_audio(audio_bytes: bytes) -> AudioAnalysis:
    """Validate a browser-recorded WAV and run the same participant-only RFA path."""
    samples, sample_rate = _read_wav(audio_bytes)
    duration = samples.shape[0] / sample_rate
    if duration < MICROPHONE_MIN_SECONDS:
        raise ValueError(
            "Microphone recording must be at least 20 seconds. Record for about "
            "20-60 seconds, then stop and analyze it."
        )
    if duration > MICROPHONE_MAX_SECONDS:
        raise ValueError(
            "Microphone recording must be no longer than 60 seconds. Record a "
            "shorter clip and try again."
        )
    return analyze_wav(audio_bytes, participant_only=True)
