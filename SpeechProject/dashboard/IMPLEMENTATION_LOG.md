# RHYTHM-Lab Implementation Log

## 2026-12-26 — Initial dashboard implementation

- **Task:** Create the separate Streamlit dashboard foundation, load saved
  classification/regression results, add WAV-based RFA analysis, and gate
  inference on saved-test parity.
- **Created:** `app.py`, `modules\__init__.py`, `modules\config.py`,
  `modules\results.py`, `modules\audio_analysis.py`, `modules\inference.py`,
  `tests\test_dashboard.py`, `requirements.txt`, and the three handover docs.
- **Modified:** No original research files, datasets, models, or results.
- **Dependencies:** Plotly was missing and installed from the dashboard
  requirements; Streamlit and the research libraries were already available
  in the selected environment. ffmpeg/ffprobe were not found.
- **Tests:** The requested command from `SpeechProject`,
  `.\.venv\Scripts\python.exe -B -m unittest discover -s dashboard\tests -v`,
  ran 7 tests and passed. Initial attempt exposed a dashboard test import-path
  error (`No module named 'modules'`); fixed by adding the dashboard directory
  to `sys.path` in `tests/test_dashboard.py`.
- **Result:** Streamlit AppTest rendered all five navigation choices without
  exceptions. Real-browser testing was unavailable. Existing processed WAV
  `adrso130_combined.wav` produced 40 finite RFA features (AM `(200, 50)`, FM
  `(208, 50)`). Saved-model parity passed at 72.86%, confusion `((21, 14),
  (5, 30))`; inference produced `ad` / `AD-class speech pattern`. Both saved global
  SHAP images were present and nonempty. Saved metrics and plots were read
  from existing research artifacts.
- **Modified:** `tests/test_dashboard.py` and the three dashboard handover
  documents only. Research code, data, models, and saved result files were
  not modified.
- **Remaining:** Repeat UI checks in a real browser when browser automation is
  available, and verify a real interactive upload there. MP3/M4A, automatic
  diarization, individual SHAP, transcription, PDF export,
  and regression inference remain out of scope.

## 2026-12-26 — Live microphone recording

- **Task:** Add real browser microphone recording to Voice Studio and route
  recordings through existing RFA extraction and saved-model inference.
- **Implementation:** Installed Streamlit 1.46.1 supports `st.audio_input`.
  Added its native Start/Stop recorder with 20-60 second post-recording
  duration validation, a participant-only/mixed-speaker warning, and a
  processing action. Accepted WAV bytes call
  `analyze_wav(..., participant_only=True)`, preserving feature order,
  validation, scaler, saved Decision Tree, and label mapping. The recorder
  widget state is cleared after success or error. RFA's intermediate temporary
  WAV is deleted by the existing cleanup. Recordings are not written as
  persistent files.
- **Tests:** Required unittest command passed **9 tests**. Added coverage for
  a valid 20-second recording calling the shared WAV pipeline, and for empty,
  malformed, too-short, and too-long recordings. Voice Studio `AppTest`
  rendered the microphone recorder and existing WAV uploader without errors.
- **Pipeline check:** A 50.19-second existing processed WAV passed the
  microphone handler, produced 40 finite features (AM `(200, 50)`, FM
  `(197, 50)`), passed saved-model parity, and returned `ad` / `Probable AD
  class`. This tests a compatible WAV payload, not live hardware capture.
- **Real-device status:** Live recording was **not verified on a physical
  microphone**; no browser/device capture session was available. Verify browser
  permissions and actual Start/Stop capture on a real device next.
- **Modified:** `app.py`, `modules/audio_analysis.py`,
  `tests/test_dashboard.py`, and all three handover documents. Research files,
  dataset, models, and saved outputs were not modified.

## 2026-12-26 — Neutral prediction display and local transcription

- **Task:** Replace diagnostic-sounding class names with neutral research
  terminology, show the saved test accuracy separately from each prediction,
  and add local speech-to-text without changing classifier inputs.
- **Environment/dependencies:** Inspected the project venv first. It had
  PyTorch 2.7.1 but no Faster-Whisper, CTranslate2, Whisper, or Vosk. Installed
  `faster-whisper>=1.2,<2`: Faster-Whisper 1.2.1, CTranslate2 4.9.5, PyAV
  19.1.0, ONNX Runtime 1.32.0, and tokenizers 0.23.3. Chose compact English
  `base.en` on CPU int8 for the i7/16 GB environment. Model weights were
  downloaded for the local check; recorded audio is not sent to an API.
- **Implementation:** Added `modules/transcription.py`. It decodes WAV bytes
  with SoundFile, converts to mono/resamples to 16 kHz in memory, and calls
  Faster-Whisper. No audio temp file is made. The microphone analysis action
  attempts transcription after RFA extraction; WAV uploads have a separate
  transcription button. On transcription error, the transcript is cleared and
  an error appears while the RFA result remains available. Transcript text is
  displayed in a copyable code block and is not passed to `predict_features`.
- **Prediction wording:** Verified saved mapping remains `ad=0`, `cn=1` through
  `validate_saved_test_run()` parity. Display strings are “AD-class speech
  pattern” and “CN-class speech pattern”. The app calls these experimental
  model outputs, displays the verified 72.86% test-set accuracy separately,
  and says it is not individual confidence. No probabilities are shown.
- **Compatibility finding:** Faster-Whisper's file-like decode hit a PyAV
  19.1 unexpected `metadata_errors` keyword. Passing a SoundFile-decoded,
  resampled NumPy waveform avoids that path and worked with local CPU
  inference.
- **Verification:** A 50.19-second existing local WAV produced a nonempty
  314-character transcript; output text was not printed. The same audio passed
  existing RFA extraction (40 finite features), saved-test parity (72.86%),
  and saved-model inference with class ID 0 mapped to `ad` / “AD-class speech
  pattern”. Voice Studio AppTest showed both the native recorder and WAV
  uploader, with no app exceptions. Physical microphone capture remains
  unverified on a real device.
- **Tests:** Final requested unittest command passed **13/13** in 10.466s.
  Added both-class wording/mapping, transcript-exclusion, text assembly, empty
  recognition, and model/decoder failure tests. An intermediate run had two
  mock tests fail because their fake bytes were not valid WAV; fixtures were
  corrected to use in-memory WAV data and the final run passed.
- **Modified:** `app.py`, `modules/inference.py`, new
  `modules/transcription.py`, `requirements.txt`, `tests/test_dashboard.py`,
  and all three handover documents. No research pipeline, dataset, saved
  classifier/scaler, or research result was modified.
