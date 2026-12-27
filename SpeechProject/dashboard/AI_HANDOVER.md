# RHYTHM-Lab AI Handover

## Read this first

This is the continuation guide for a separate Streamlit dashboard in
`SpeechProject\dashboard`. Read `PROJECT_STATUS.md` next, then inspect only
the files related to the next pending task.

## Project roots

- Workspace root: `C:\Users\MY PC\Downloads\ADReSSo21\ADReSSo21`
- Research project: `C:\Users\MY PC\Downloads\ADReSSo21\ADReSSo21\SpeechProject`
- Dashboard: `C:\Users\MY PC\Downloads\ADReSSo21\ADReSSo21\SpeechProject\dashboard`
- Existing dataset: sibling directory `..\diagnosis`; do not move or copy it.

## Important research files

- Classification training: `models\classification\ml_models\clasification_training.py`
- AM/FM feature extraction: `features\get_am_fm_spectrogram_feats.py`
- AM/FM spectra: `features\module_spectrogram.py`, `features\module_F0.py`,
  `features\rfa_single_conf.py`
- Participant segment concatenation:
  `features\pre_processing_audio_files_train.py` and
  `features\pre_processing_audio_files_test.py`
- Classification result CSVs:
  `data\results\specstrides_200_specwindowsecs_5\classification_dt_combined_results.csv`
  and `classification_svc_combined_results.csv`

## Saved model/input contract

- Model:
  `data\results\specstrides_200_specwindowsecs_5\classification\num_R_form_4\dct_num_4\feat_type_combined\best_DT_model.pkl`
- Scaler in the same folder: `scaler_SVC.pkl`. Despite the name, it is the
  scaler used for both SVC and DT in that configuration.
- Selected feature CSVs:
  `data\train_csv_specstrides_200_specwindowsecs_5\dct_num_4_num_R_form_4_combined.csv`
  and matching file in `test_csv_specstrides_200_specwindowsecs_5`.
- Exact order: `var_am_1..4`, `var_fm_1..4`, `dct_am_1..16`,
  `dct_fm_1..16` (40 columns; `mmse` and `dx` are labels, not inputs).
- The original feature helper emits DCT-first values. `modules/inference.py`
  reorders by feature names before applying the scaler.
- Label IDs are explicitly mapped as `ad=0`, `cn=1`, matching the sorted
  `LabelEncoder` classes; the saved-test parity check must pass before
  predictions are enabled.

## How the app works

`app.py` provides Overview, Voice Studio, RFA Visualisation, AI Analysis, and
Model Performance sections. It reads saved classification and regression
tables and saved global DT SHAP images. Voice Studio accepts WAV uploads and
uses Streamlit's native browser microphone recorder (`st.audio_input`).
Microphone recordings are accepted from 20 through 60 seconds and analyzed as
participant-only speech. Mixed speakers are not separated; use WAV upload with
manual participant intervals for mixed recordings. Both routes use the same
original AM/FM RFA feature functions. The saved DT/scaler are used only after
`validate_saved_test_run()` matches existing test metrics and confusion
counts. Microphone bytes stay in Streamlit session memory until analysis; the
widget state is cleared after processing. RFA's intermediate WAV is temporary
and deleted after extraction. Faster-Whisper `base.en` transcribes locally on
CPU with int8; audio is decoded and resampled in memory and is not sent to an
API. The transcript is displayed with a copy control but is not an input to
the classifier. WAV uploads have a separate local transcription action.

## Run and test

Run these from the `SpeechProject` directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s dashboard\tests -v
```

Install dashboard dependencies if needed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
```

## Current implementation state

The core navigation, result pages, WAV and browser microphone analysis paths,
and saved-model validation are implemented. Consult `PROJECT_STATUS.md` for the latest test
results; do not claim a feature works unless that file records a passing test.

## Verification completed 2026-12-26

- Required command from `SpeechProject`:
  `.\.venv\Scripts\python.exe -B -m unittest discover -s dashboard\tests -v`
  completed with **13 tests passing** after transcription tests were added. Initial
  run failed to import `modules`
  because unittest discovery did not add `dashboard` to `sys.path`; the test
  file now adds its dashboard directory before imports. This changes only the
  dashboard test harness.
- Streamlit `AppTest` rendered all five navigation choices without exceptions.
  This is in-process UI testing, not a real browser session; browser testing
  was unavailable in this environment.
- Installed Streamlit is 1.46.1 and provides `st.audio_input`. Voice Studio
  renders the microphone recorder and the existing WAV uploader. The native
  recorder supplies browser microphone capture and Start/Stop controls; the
  app checks duration after Stop and accepts 20-60 seconds.
- Microphone handler tests pass for a 20-second recording payload, malformed
  or empty audio, and recordings outside the accepted duration. An existing
  50.19-second WAV (`adrso028_combined.wav`) passed through the microphone
  handler, generated 40 finite features, and produced a parity-gated saved-DT
  output. This tests processing of a microphone-format WAV payload, not actual
  physical microphone capture.
- Actual microphone recording was **not verified on a real device** because
  no browser/device microphone session was available. Do not report hardware
  capture as passed until it is exercised in a browser with microphone access.
- Local transcription was verified with Faster-Whisper 1.2.1, CTranslate2
  4.9.5, CPU int8, and the compact `base.en` model on an existing 50.19-second
  WAV. It returned nonempty text (314 characters); transcript content was not
  printed in verification output. Audio bytes remained local. SoundFile
  decoding and resampling to 16 kHz avoids a PyAV 19.1 file-like decoder
  incompatibility encountered with this Faster-Whisper release.
- Saved-model parity confirms `ad=0`, `cn=1`; selected test accuracy is 72.86%.
  The UI displays “AD-class speech pattern” or “CN-class speech pattern” and
  explains that test accuracy is not confidence for an individual result. No
  probabilities are displayed.
- Processed WAV smoke check: `adrso130_combined.wav` yielded 40 finite RFA
  features, AM array `(200, 50)`, FM array `(208, 50)`, and saved-model output
  `ad` / `AD-class speech pattern`. Saved test parity passed at 72.86%, confusion
  counts `((21, 14), (5, 30))`.
- Both selected saved global SHAP images exist and are nonempty. Metrics are
  loaded from the saved classifier result CSVs; no synthetic metrics or plots
  were introduced.
- The upload widget rendered, and the WAV analysis function was exercised
  with bytes read from an existing processed WAV. A real interactive browser
  upload was not verified.
- Only `dashboard/tests/test_dashboard.py` and the three dashboard handover
  documents changed. No research sources, data, model, or result artifacts
  were modified.

## Pending / known limits

- MP3/M4A requires ffmpeg/ffprobe; neither was found on PATH during setup.
- Automatic diarization, per-upload SHAP, timestamping,
  behavior analysis, PDF export, and MMSE inference are not implemented.
- The native recorder does not impose a live 60-second stop timer; it checks
  duration after recording and rejects clips shorter than 20 or longer than
  60 seconds.
- First transcription may download the `base.en` model weights. If download or
  local inference fails, Voice Studio shows a transcription error while
  keeping RFA analysis and classification available.
- The classifier is research-only; it is not a clinical diagnostic tool.
- Keep new code and documentation inside `dashboard`. Never retrain models,
  alter training scripts, or modify the dataset or saved research outputs
  without explicit user approval.

## Continuation procedure

1. Read this file and `PROJECT_STATUS.md`.
2. Verify the current app/test state before editing.
3. Work only on the highest-priority pending task.
4. Run focused tests, document actual results, and update all three handover
   documents before stopping.
