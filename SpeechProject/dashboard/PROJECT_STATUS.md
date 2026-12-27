# RHYTHM-Lab Project Status

Updated: 2026-12-26

## Objective

Build a Streamlit research dashboard for the existing AM/FM Rhythm Formant
Analysis (RFA) dementia-classification and MMSE-assessment project. The
dashboard is a demonstration and must never be described as a clinical
diagnostic tool.

## Existing research pipeline

The research pipeline is in the parent `SpeechProject` directory and is not
part of this dashboard. It has saved AM/FM features, 75 SVC and 75 Decision
Tree classification configurations, trained model/scaler pickles, evaluation
CSVs, SHAP outputs, and completed ML/statistical MMSE regression runs.
Dashboard code must read those results and reuse the original feature
functions; it must not retrain or overwrite them.

## Dashboard architecture

- `app.py`: sidebar navigation and the five dashboard sections.
- `modules/config.py`: paths to research data and the selected saved model.
- `modules/results.py`: read-only classification and regression CSV loading.
- `modules/audio_analysis.py`: WAV validation, manual participant-segment
  concatenation, original AM/FM feature extraction, and plots' source arrays.
- `modules/inference.py`: exact selected model/scaler, feature schema, label
  mapping, and saved-test parity validation.
- `modules/transcription.py`: local Faster-Whisper base.en transcription on
  CPU int8, with in-memory WAV decoding and resampling.
- `tests/test_dashboard.py`: focused result, inference, and audio tests.

All dashboard files are contained in this folder. No original research source,
dataset, trained model, or result was modified.

## Completed features

- Home / Overview, Voice Studio, RFA Visualisation, AI Analysis, and Model
  Performance navigation.
- Saved classification tables, best configurations, classifier comparison,
  saved DT confusion counts, and global DT SHAP plots.
- MMSE regression summary tables from the saved ML and statistical runs.
- WAV upload, audio playback, waveform/quality checks, participant-only or
  manual time intervals, and reuse of original AM/FM RFA functions.
- Native Streamlit browser microphone recorder with Start/Stop controls,
  accepted duration of 20-60 seconds, participant-only warning, the same RFA
  feature extraction path, and the same parity-gated saved-model inference.
- Microphone widget state is cleared after processing; its bytes are held in
  session memory only, and the feature extractor deletes its temporary WAV.
- Local Faster-Whisper transcription for microphone recordings and a separate
  button for WAV uploads. Transcripts have a copy control and remain separate
  from the classifier's 40 AM/FM feature inputs.
- Prediction display uses neutral AD-class/CN-class speech-pattern labels,
  shows the saved 72.86% test accuracy separately, and states it is not an
  individual prediction confidence or clinical diagnosis.
- Saved DT/scaler inference is enabled only if existing test-row validation
  exactly reproduces the stored metrics and confusion counts.
- Dark navy/blue styling and interactive Plotly figures.

## Partial / not implemented

- MP3/M4A upload is not enabled because ffmpeg/ffprobe are not available on
  PATH. WAV upload remains available.
- Manual intervals are supported; automatic VAD/speaker diarization is not.
- Real microphone hardware capture has not been verified on a physical device
  in this environment. Streamlit 1.46.1 exposes `st.audio_input`, and
  `AppTest` confirms the recorder and WAV uploader render in Voice Studio.
- Per-upload SHAP, timestamps, speech
  behavior analysis, and PDF report generation are not implemented.
- Regression results are display-only; there is no regression inference for
  uploaded audio.

## Research inputs and artifacts

- Workspace dataset: `..\diagnosis`; training audio/segments are under
  `..\diagnosis\train`, and test audio/segments under
  `..\diagnosis\test-dist`.
- Selected DT model: `..\data\results\specstrides_200_specwindowsecs_5\classification\num_R_form_4\dct_num_4\feat_type_combined\best_DT_model.pkl`.
- Selected scaler: same folder, `scaler_SVC.pkl` (shared scaler used for DT).
- Classifier metric tables:
  `..\data\results\specstrides_200_specwindowsecs_5\classification_dt_combined_results.csv`
  and `classification_svc_combined_results.csv`.
- Selected input schema is 40 features, in order:
  `var_am_1..4`, `var_fm_1..4`, `dct_am_1..16`, `dct_fm_1..16`.
  The raw helper emits DCT first; inference reorders to the training CSV order.
- Best DT configuration is combined / DCT 4 / R-form 4. Model and scaler are
  loaded only for inference; no training occurs in the dashboard.

## Dependencies and installation

Dashboard dependencies are declared in `requirements.txt`. The existing
`SpeechProject\.venv` already supplies Streamlit and the research stack;
Plotly was installed from the dashboard requirements. Installed Faster-Whisper
1.2.1, CTranslate2 4.9.5, PyAV 19.1.0, ONNX Runtime 1.32.0, and tokenizers
0.23.3 via `faster-whisper>=1.2,<2`. CPU int8 `base.en` weights were downloaded
for local testing. Audio is never sent to an external transcription service.
ffmpeg/ffprobe were not found, so compressed-audio upload is disabled.

## Tests and current result

Required command, run from `SpeechProject` on 2026-12-26:

```text
.\.venv\Scripts\python.exe -B -m unittest discover -s dashboard\tests -v
Ran 13 tests in 10.466s
OK
```

The first run failed during test import (`ModuleNotFoundError: No module named
'modules'`) because unittest discovery did not add `dashboard` to `sys.path`.
`dashboard/tests/test_dashboard.py` now adds its dashboard directory before
the imports. All 13 tests pass. Coverage includes saved classification/
regression tables, exact saved-model test metric and confusion parity, feature
schema/order, interval handling, invalid microphone recordings, delegation of
valid microphone WAV bytes to the shared RFA pipeline, short-audio rejection,
real RFA extraction from an existing processed WAV, neutral labels for both
saved class IDs, local transcription output assembly, empty-recognition and
transcription failure errors, and that transcript is not an inference input.

Streamlit `AppTest` rendered all five navigation choices without exceptions.
It also confirmed that Voice Studio renders one native audio-input recorder
and the existing WAV uploader. This verifies in-process render paths;
real-browser and physical-microphone testing were unavailable. Voice Studio's
audio input and WAV upload widgets were both present without Streamlit errors.

That WAV produced 40 finite features, AM shape `(200, 50)`, and FM shape
`(208, 50)`. Saved-test validation passed with accuracy `51/70` (72.86%) and
confusion counts `((21, 14), (5, 30))`; inference returned encoded class 0,
`ad`, displayed as `AD-class speech pattern`. Both saved global SHAP image artifacts
exist and are nonempty. Overview/best-model metrics load from the saved
classification CSVs (DT 72.9%, SVC 68.6%); regression views read the saved
regression tables. No models were retrained and no research artifacts changed.

The microphone handler accepted the existing 50.19-second
`adrso028_combined.wav` as a microphone-format WAV payload, generated 40 finite
features (AM `(200, 50)`, FM `(197, 50)`), passed saved-test parity, and
returned `ad` / `AD-class speech pattern`. The payload was an existing processed WAV,
so this confirms audio processing and inference but **does not verify live
recording on a real device**. The native recorder checks 20-60 second duration
after Stop; it does not force a 60-second stop.

Faster-Whisper 1.2.1 with CPU int8 `base.en` produced a nonempty 314-character
transcript from the same 50.19-second local WAV. Transcript text was not
printed in verification output. The model ran locally; only model weights were
downloaded. PyAV 19.1's file-like decode path raised an unexpected-keyword
error, so the dashboard uses SoundFile to decode and resample to a 16 kHz
in-memory waveform before Faster-Whisper. This path succeeded.

## Known limitations

- Training inputs are participant-only segments concatenated into one sample.
  Whole-recording inference is offered only when the user confirms the WAV
  contains participant speech alone.
- The DT's saved test metrics were selected across 75 configurations using
  the test set; show this test-selection caveat.
- The metrics use encoded `dx` labels. The saved-test validation checks the
  explicit `ad=0`, `cn=1` mapping against the saved confusion counts.
- The displayed 72.86% is saved test-set accuracy, not a probability or
  confidence estimate for an individual classification. Predictions are
  labeled as experimental research outputs and are not diagnoses.
- Audio is processed in memory and via a temporary WAV that is deleted after
  extraction. The dashboard does not persist user recordings.

## Next steps (priority order)

1. Repeat the five-page UI check in a browser when browser automation is
   available and verify microphone permissions, Start/Stop, and a 20-60 second
   real-device recording end to end.
2. Add compressed formats only after installing/verifying a local ffmpeg
   converter.
3. Consider per-upload SHAP, regression inference, and PDF
   reporting as separately validated features.
