from io import BytesIO
from pathlib import Path
import inspect
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

# unittest discovery adds dashboard/tests, not dashboard, to sys.path. Keep the
# documented discovery command runnable from the SpeechProject root.
DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from modules.audio_analysis import (
    _concatenate_intervals,
    analyze_microphone_audio,
    analyze_wav,
    parse_intervals,
)
from modules.config import PROJECT_ROOT
from modules.inference import (
    DX_DISPLAY_NAMES,
    DX_TO_CLASS_ID,
    FEATURE_COLUMNS,
    InferenceError,
    ModelBundle,
    _ordered_feature_frame,
    predict_features,
    validate_saved_test_run,
)
from modules.results import (
    best_configuration,
    best_regression_configuration,
    load_classifier_results,
    load_regression_results,
)
from modules.transcription import TranscriptionError, transcribe_audio


class ResultsTests(unittest.TestCase):
    def test_saved_classification_tables_have_all_configurations(self) -> None:
        dt_results, svc_results = load_classifier_results()
        self.assertEqual(len(dt_results), 75)
        self.assertEqual(len(svc_results), 75)
        best_dt = best_configuration(dt_results)
        self.assertEqual(best_dt["feat_set"], "combined")
        self.assertEqual(int(best_dt["dct_num"]), 4)
        self.assertEqual(int(best_dt["num_R_form"]), 4)
        self.assertAlmostEqual(float(best_dt["test_Accuracy"]), 51 / 70)

    def test_saved_regression_tables_are_available(self) -> None:
        tables = load_regression_results()
        self.assertEqual(len(tables), 4)
        for table in tables.values():
            self.assertEqual(len(table), 75)
            self.assertGreaterEqual(
                float(best_regression_configuration(table)["test_mae"]),
                0.0,
            )


class InferenceTests(unittest.TestCase):
    def test_feature_frame_enforces_exact_schema_and_order(self) -> None:
        values = {name: float(index) for index, name in enumerate(FEATURE_COLUMNS)}
        frame = _ordered_feature_frame(values)
        self.assertEqual(tuple(frame.columns), FEATURE_COLUMNS)
        self.assertEqual(frame.shape, (1, 40))

        with self.assertRaises(InferenceError):
            _ordered_feature_frame(values | {"unknown": 1.0})

        missing = dict(values)
        missing.pop("var_am_1")
        with self.assertRaises(InferenceError):
            _ordered_feature_frame(missing)

    def test_saved_model_reproduces_recorded_test_metrics(self) -> None:
        report = validate_saved_test_run()
        self.assertTrue(report.passed, report.message)
        self.assertAlmostEqual(report.accuracy or 0.0, 51 / 70)
        self.assertEqual(report.confusion, ((21, 14), (5, 30)))
        self.assertEqual(DX_TO_CLASS_ID, {"ad": 0, "cn": 1})

    def test_both_neutral_prediction_labels_match_saved_class_mapping(self) -> None:
        class FixedScaler:
            def transform(self, values):
                return values.to_numpy()

        class FixedModel:
            def __init__(self, class_id):
                self.class_id = class_id

            def predict(self, _values):
                return np.array([self.class_id])

        features = {name: float(index) for index, name in enumerate(FEATURE_COLUMNS)}
        for dx, class_id in DX_TO_CLASS_ID.items():
            bundle = ModelBundle(FixedModel(class_id), FixedScaler())
            prediction = predict_features(features, bundle=bundle)
            self.assertEqual(prediction["dx"], dx)
            self.assertEqual(prediction["display_label"], DX_DISPLAY_NAMES[dx])
        self.assertEqual(DX_DISPLAY_NAMES["ad"], "AD-class speech pattern")
        self.assertEqual(DX_DISPLAY_NAMES["cn"], "CN-class speech pattern")
        self.assertNotIn("transcript", inspect.signature(predict_features).parameters)


class AudioInputTests(unittest.TestCase):
    @staticmethod
    def _recording_bytes(duration: int, sample_rate: int = 1_000) -> bytes:
        samples = np.zeros((duration * sample_rate, 1), dtype=np.float32)
        encoded = BytesIO()
        sf.write(encoded, samples, sample_rate, format="WAV", subtype="PCM_16")
        return encoded.getvalue()

    def test_interval_parser_and_concatenation(self) -> None:
        intervals = parse_intervals("1.0-2.0, 3.0-4.0")
        self.assertEqual(intervals, [(1.0, 2.0), (3.0, 4.0)])
        samples = np.arange(100, dtype=np.float32).reshape(50, 2)
        combined = _concatenate_intervals(samples, 10, intervals)
        self.assertEqual(combined.shape, (20, 2))

        with self.assertRaises(ValueError):
            _concatenate_intervals(samples, 10, [(0.0, 1.5), (1.0, 2.0)])

    def test_short_audio_is_rejected_before_rfa_calculation(self) -> None:
        samples = np.ones((4_000, 1), dtype=np.float32) * 0.1
        encoded = BytesIO()
        sf.write(encoded, samples, 1_000, format="WAV", subtype="PCM_16")
        with self.assertRaisesRegex(ValueError, "longer than 6 seconds"):
            analyze_wav(
                encoded.getvalue(),
                participant_only=True,
            )

    def test_microphone_recording_uses_the_existing_wav_rfa_pipeline(self) -> None:
        recording = self._recording_bytes(20)
        expected_analysis = object()
        with patch("modules.audio_analysis.analyze_wav", return_value=expected_analysis) as analyze:
            result = analyze_microphone_audio(recording)

        self.assertIs(result, expected_analysis)
        analyze.assert_called_once_with(recording, participant_only=True)

    def test_invalid_microphone_recordings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            analyze_microphone_audio(b"")
        with self.assertRaisesRegex(ValueError, "Could not decode"):
            analyze_microphone_audio(b"not a WAV recording")
        with self.assertRaisesRegex(ValueError, "at least 20 seconds"):
            analyze_microphone_audio(self._recording_bytes(19))
        with self.assertRaisesRegex(ValueError, "no longer than 60 seconds"):
            analyze_microphone_audio(self._recording_bytes(61))

    def test_existing_processed_wav_generates_40_real_rfa_features(self) -> None:
        processed_root = PROJECT_ROOT / "data" / "processed" / "train" / "audio"
        existing_wavs = list(processed_root.rglob("*_combined.wav"))
        if not existing_wavs:
            self.skipTest("No saved processed training WAV is available for the smoke test.")
        existing_wav = min(existing_wavs, key=lambda path: sf.info(str(path)).duration)
        result = analyze_wav(existing_wav.read_bytes(), participant_only=True)
        self.assertEqual(len(result.features), 40)
        self.assertTrue(np.isfinite(result.features.to_numpy()).all())
        self.assertGreater(result.am_magnitude.shape[0], 0)
        self.assertGreater(result.fm_magnitude.shape[0], 0)


class TranscriptionTests(unittest.TestCase):
    @staticmethod
    def _wav_bytes() -> bytes:
        encoded = BytesIO()
        sf.write(encoded, np.zeros(8_000, dtype=np.float32), 8_000, format="WAV")
        return encoded.getvalue()

    def test_local_transcription_returns_model_text(self) -> None:
        class FakeModel:
            def transcribe(self, audio, **kwargs):
                self.audio = audio
                self.kwargs = kwargs
                return [
                    SimpleNamespace(text=" Hello there."),
                    SimpleNamespace(text=" How are you? "),
                ], SimpleNamespace(language="en")

        model = FakeModel()
        with patch("modules.transcription._load_model", return_value=model):
            transcript = transcribe_audio(self._wav_bytes())

        self.assertEqual(transcript, "Hello there. How are you?")
        self.assertEqual(model.kwargs["language"], "en")

    def test_transcription_failure_is_reported_without_fake_text(self) -> None:
        with self.assertRaisesRegex(TranscriptionError, "recording is empty"):
            transcribe_audio(b"")

        class FailingModel:
            def transcribe(self, _audio, **_kwargs):
                raise OSError("decoder unavailable")

        with patch("modules.transcription._load_model", return_value=FailingModel()):
            with self.assertRaisesRegex(TranscriptionError, "Local transcription failed"):
                transcribe_audio(self._wav_bytes())

    def test_empty_recognition_result_is_an_error(self) -> None:
        class SilentModel:
            def transcribe(self, _audio, **_kwargs):
                return [], SimpleNamespace(language="en")

        with patch("modules.transcription._load_model", return_value=SilentModel()):
            with self.assertRaisesRegex(TranscriptionError, "No speech was recognized"):
                transcribe_audio(self._wav_bytes())


if __name__ == "__main__":
    unittest.main()
