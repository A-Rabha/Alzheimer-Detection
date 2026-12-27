from pathlib import Path
import sys
import hashlib
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st


DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from modules.audio_analysis import (
    analyze_microphone_audio,
    analyze_wav,
    parse_intervals,
)
from modules.config import (
    SELECTED_DT_SHAP_BAR,
    SELECTED_DT_SHAP_BEESWARM,
    SELECTED_MODEL_DIR,
)
from modules.inference import (
    InferenceError,
    predict_features,
    validate_saved_test_run,
)
from modules.transcription import TranscriptionError, transcribe_audio
from modules.results import (
    best_configuration,
    best_regression_configuration,
    confusion_matrix_from_row,
    load_classifier_results,
    load_regression_results,
)


st.set_page_config(
    page_title="RHYTHM-Lab",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp {
        background:
            radial-gradient(circle at 85% 5%, rgba(39, 111, 211, .18), transparent 30%),
            linear-gradient(145deg, #07111f 0%, #0b1830 52%, #0b1220 100%);
        color: #e7eef8;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07101d 0%, #0b1830 100%);
        border-right: 1px solid rgba(112, 157, 218, .18);
    }
    .rhythm-card {
        padding: 1.1rem 1.2rem;
        border-radius: 16px;
        background: rgba(18, 35, 60, .82);
        border: 1px solid rgba(108, 158, 225, .22);
        box-shadow: 0 12px 32px rgba(0, 0, 0, .18);
    }
    .rhythm-kicker {
        color: #8ebcff;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .76rem;
        font-weight: 700;
    }
    .rhythm-title { color: #f4f8ff; font-weight: 800; }
    .rhythm-muted { color: #b8c7dc; }
    div[data-testid="stMetric"] {
        background: rgba(18, 35, 60, .78);
        border: 1px solid rgba(108, 158, 225, .20);
        padding: 1rem;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_header(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    st.caption(subtitle)


def load_saved_results() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    try:
        return load_classifier_results()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not load saved research results: {exc}")
        return None


def render_overview() -> None:
    st.markdown(
        """
        <div class="rhythm-card">
          <div class="rhythm-kicker">Speech rhythm research dashboard</div>
          <h1 class="rhythm-title">RHYTHM-Lab</h1>
          <p class="rhythm-muted">
            Explore the saved AM/FM Rhythm Formant Analysis experiments,
            inspect genuine rhythm spectrograms, and cautiously test a
            participant-level research classifier.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    results = load_saved_results()
    if results is not None:
        dt_results, svc_results = results
        dt_best = best_configuration(dt_results)
        svc_best = best_configuration(svc_results)
        columns = st.columns(4)
        columns[0].metric("Configurations / classifier", "75")
        columns[1].metric("Best saved DT accuracy", f"{dt_best['test_Accuracy']:.1%}")
        columns[2].metric("Best saved SVC accuracy", f"{svc_best['test_Accuracy']:.1%}")
        columns[3].metric("Selected DT setup", "Combined · DCT 4 · R-form 4")

    st.markdown("### Research workflow")
    st.markdown(
        """
        1. **Voice Studio** accepts a WAV and asks you to identify participant speech.
        2. **RFA Visualisation** displays AM/FM rhythm outputs from the original project functions.
        3. **AI Analysis** shows the saved, global test-set SHAP plots.
        4. **Model Performance** compares the saved 75-configuration SVC and DT tables.
        """
    )
    st.warning(
        "Research demonstration only. It is not a medical device and cannot "
        "diagnose Alzheimer’s disease."
    )
    st.info(
        "The classifier was trained on annotated participant-only speech. "
        "For a multi-speaker recording, use manual participant intervals; "
        "the app does not automatically identify speakers."
    )


def _validation_status() -> bool:
    if "saved_model_validation" not in st.session_state:
        try:
            st.session_state["saved_model_validation"] = validate_saved_test_run()
        except (FileNotFoundError, InferenceError, OSError, ValueError) as exc:
            st.session_state["saved_model_validation"] = None
            st.session_state["saved_model_validation_error"] = str(exc)

    validation = st.session_state["saved_model_validation"]
    if validation is None:
        st.error(
            "Prediction is disabled because saved-model validation could not "
            f"complete: {st.session_state.get('saved_model_validation_error', 'unknown error')}"
        )
        return False
    if not validation.passed:
        st.error("Prediction is disabled: " + validation.message)
        return False
    st.success(
        f"Saved model validated against existing test features "
        f"({validation.accuracy:.1%} accuracy). No model was retrained."
    )
    return True


def _waveform_figure(analysis) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=analysis.waveform_time,
            y=analysis.waveform,
            mode="lines",
            name="Waveform",
            line={"color": "#5aa9ff", "width": 1},
        )
    )
    figure.update_layout(
        title="Participant audio waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        height=300,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return figure


def _line_figure(
    title: str,
    x: np.ndarray,
    y: np.ndarray,
    x_label: str,
    y_label: str,
    color: str,
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=title,
            line={"color": color, "width": 1.5},
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_dark",
        height=300,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return figure


def _spectrogram_figure(
    title: str,
    magnitude: np.ndarray,
    frequency: np.ndarray,
    duration: float,
) -> go.Figure:
    if magnitude.ndim != 2 or magnitude.shape[1] < 2:
        raise ValueError(f"{title} spectrogram has an unexpected array shape.")
    z = magnitude[:, 1:].T
    x = np.linspace(0.0, duration, z.shape[1])
    y = frequency[1:]
    figure = go.Figure(
        data=[
            go.Heatmap(
                x=x,
                y=y,
                z=z,
                colorscale="Turbo",
                colorbar={"title": "Magnitude"},
            )
        ]
    )
    figure.update_layout(
        title=title,
        xaxis_title="Position in selected speech (seconds)",
        yaxis_title="Rhythm modulation frequency (Hz)",
        template="plotly_dark",
        height=420,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return figure


MICROPHONE_WIDGET_KEY = "voice_studio_microphone_recording"


def _process_microphone_recording() -> None:
    recording = st.session_state.get(MICROPHONE_WIDGET_KEY)
    try:
        if recording is None:
            raise ValueError("Record a microphone clip before analyzing it.")
        audio_bytes = recording.getvalue()
        source_id = hashlib.sha256(audio_bytes).hexdigest()
        analysis = analyze_microphone_audio(audio_bytes)
        st.session_state["rfa_analysis"] = analysis
        st.session_state["rfa_audio_name"] = "Live microphone recording"
        st.session_state["rfa_source_id"] = source_id
        st.session_state.pop("rfa_prediction", None)
        try:
            transcript = transcribe_audio(audio_bytes)
        except TranscriptionError as exc:
            st.session_state.pop("speech_transcript", None)
            st.session_state.pop("speech_transcript_source_id", None)
            st.session_state["transcription_error"] = str(exc)
            st.session_state["transcription_error_source_id"] = source_id
        else:
            st.session_state["speech_transcript"] = transcript
            st.session_state["speech_transcript_source_id"] = source_id
            st.session_state.pop("transcription_error", None)
            st.session_state.pop("transcription_error_source_id", None)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        st.session_state["microphone_analysis_error"] = str(exc)
    finally:
        # Clear Streamlit's in-session recorder value after either outcome.
        if MICROPHONE_WIDGET_KEY in st.session_state:
            del st.session_state[MICROPHONE_WIDGET_KEY]


def _render_audio_analysis(source_id: str | None = None) -> None:
    if source_id:
        if st.session_state.get("speech_transcript_source_id") == source_id:
            st.markdown("### Local speech transcript")
            st.code(st.session_state["speech_transcript"], language=None)
            st.caption(
                "Use the copy control on the transcript block to copy the text. "
                "Transcription is separate and is not used by the classifier; "
                "the research prediction uses only the 40 AM/FM features."
            )
        elif st.session_state.get("transcription_error_source_id") == source_id:
            st.error(
                "Local transcription failed: "
                + st.session_state.get("transcription_error", "Unknown transcription error.")
            )

    analysis = st.session_state.get("rfa_analysis")
    if analysis is None or st.session_state.get("rfa_source_id") != source_id:
        return

    st.markdown("### Audio checks")
    metadata = analysis.metadata
    quality_columns = st.columns(4)
    quality_columns[0].metric("Selected speech", f"{metadata.duration_seconds:.1f}s")
    quality_columns[1].metric("Analysis sample rate", f"{metadata.sample_rate:,} Hz")
    quality_columns[2].metric("Peak amplitude", f"{metadata.peak_level:.3f}")
    quality_columns[3].metric("Near-silent samples", f"{metadata.near_silent_fraction:.1%}")
    if metadata.original_sample_rate != metadata.sample_rate:
        st.info(
            f"Input was resampled from {metadata.original_sample_rate:,} Hz to "
            f"{metadata.sample_rate:,} Hz for AM-feature compatibility."
        )
    if metadata.clipped_fraction > 0.01:
        st.warning("More than 1% of samples are near clipping; recording quality may affect features.")
    if metadata.near_silent_fraction > 0.5:
        st.warning("More than half of the selected samples are near silent.")

    st.plotly_chart(_waveform_figure(analysis), use_container_width=True)
    st.markdown("### Extracted research features")
    st.caption(
        "These values are the genuine DCT-first output of the research feature "
        "helper. The inference module reorders them to the training CSV schema."
    )
    st.dataframe(
        analysis.features.rename("value").to_frame(),
        use_container_width=True,
        height=360,
    )

    prediction_available = _validation_status()
    if not prediction_available:
        return

    validation = st.session_state["saved_model_validation"]
    if validation.accuracy is not None:
        st.metric("Saved test-set accuracy", f"{validation.accuracy:.2%}")
        st.caption(
            "This is accuracy on the existing 70-sample test set. It does not "
            "represent confidence or reliability for this individual prediction."
        )
    if st.button("Run saved research classifier"):
        try:
            st.session_state["rfa_prediction"] = predict_features(analysis.features)
            st.session_state["rfa_prediction_source_id"] = source_id
        except (FileNotFoundError, InferenceError, OSError, ValueError) as exc:
            st.error(f"Prediction failed: {exc}")
    prediction = st.session_state.get("rfa_prediction")
    if prediction is not None and st.session_state.get("rfa_prediction_source_id") == source_id:
        st.markdown(
            f"**Experimental model output: {prediction['display_label']}**"
        )
        st.info(
            "This is an experimental machine-learning classification based on "
            "speech rhythm features. It is not a medical diagnosis. The model "
            "has not been clinically validated for diagnosing new individuals. "
            "False-positive and false-negative predictions are possible."
        )


def render_voice_studio() -> None:
    section_header(
        "Voice Studio",
        "Record or upload participant speech and inspect the original AM/FM RFA outputs.",
    )
    st.caption(
        "Microphone recordings must be 20-60 seconds. The browser recorder "
        "provides Start and Stop controls; duration is checked after stopping. "
        "After Stop, the analysis action also runs local transcription."
    )
    st.caption(
        "Transcription uses Faster-Whisper base.en on the local CPU (int8). "
        "Audio is not sent to a transcription service; first use may download "
        "the model weights."
    )
    st.markdown("### Live microphone recording")
    st.warning(
        "Record only the participant. If another speaker is audible, discard "
        "this clip and use a WAV upload with participant-only time intervals. "
        "No diarization is performed."
    )
    microphone_recording = st.audio_input(
        "Record participant speech (20-60 seconds)",
        key=MICROPHONE_WIDGET_KEY,
        help="Use the recorder's microphone button to start, then stop after about 20-60 seconds.",
    )
    if microphone_recording is not None:
        try:
            microphone_info = sf.info(BytesIO(microphone_recording.getvalue()))
            st.caption(f"Recorded duration: {microphone_info.duration:.1f} seconds")
        except (RuntimeError, OSError) as exc:
            st.error(f"Could not read the microphone recording: {exc}")
    st.button(
        "Analyze microphone recording with AM/FM RFA",
        key="analyze_microphone_recording",
        type="primary",
        disabled=microphone_recording is None,
        on_click=_process_microphone_recording,
    )
    microphone_error = st.session_state.pop("microphone_analysis_error", None)
    if microphone_error:
        st.error(f"Microphone analysis failed: {microphone_error}")

    st.markdown("### WAV upload")
    uploaded = st.file_uploader("Choose a WAV recording", type=["wav"])
    if uploaded is None:
        st.info(
            "Record speech above or upload a WAV file. Audio is processed in "
            "memory and is not saved by the dashboard."
        )
        _render_audio_analysis(st.session_state.get("rfa_source_id"))
        return

    audio_bytes = uploaded.getvalue()
    source_id = hashlib.sha256(audio_bytes).hexdigest()
    st.audio(audio_bytes, format="audio/wav")

    try:
        info = sf.info(BytesIO(audio_bytes))
    except (RuntimeError, OSError) as exc:
        st.error(f"Could not read WAV metadata: {exc}")
        return

    duration = float(info.duration)
    st.write(
        f"**File:** {uploaded.name}  ·  **Duration:** {duration:.2f}s  ·  "
        f"**Format:** {info.samplerate} Hz, {info.channels} channel(s)"
    )
    participant_only = st.checkbox(
        "This file contains only the participant speaking",
        value=False,
        help="Select only if there is no interviewer or other speaker in the recording.",
    )
    intervals_text = ""
    if not participant_only:
        intervals_text = st.text_input(
            "Participant speech intervals (seconds)",
            placeholder="1.2-4.8, 8.1-12.0",
            help="Enter only participant speech segments, separated by commas. "
            "The app concatenates them in time order before extracting features.",
        )

    st.warning(
        "Whole-file analysis is methodologically appropriate only when the "
        "uploaded file contains participant speech alone. For mixed speech, "
        "enter participant-only intervals."
    )
    if st.button("Analyze audio with AM/FM RFA", type="primary"):
        try:
            intervals = [] if participant_only else parse_intervals(intervals_text)
            with st.spinner("Computing the project’s AM/FM RFA features…"):
                analysis = analyze_wav(
                    audio_bytes,
                    participant_only=participant_only,
                    intervals=intervals,
                )
            st.session_state["rfa_analysis"] = analysis
            st.session_state["rfa_audio_name"] = uploaded.name
            st.session_state["rfa_source_id"] = source_id
            st.session_state.pop("rfa_prediction", None)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Audio analysis failed: {exc}")
            return

    if st.button("Transcribe WAV locally (Faster-Whisper)"):
        try:
            transcript = transcribe_audio(audio_bytes)
        except TranscriptionError as exc:
            st.session_state.pop("speech_transcript", None)
            st.session_state.pop("speech_transcript_source_id", None)
            st.session_state["transcription_error"] = str(exc)
            st.session_state["transcription_error_source_id"] = source_id
        else:
            st.session_state["speech_transcript"] = transcript
            st.session_state["speech_transcript_source_id"] = source_id
            st.session_state.pop("transcription_error", None)
            st.session_state.pop("transcription_error_source_id", None)

    _render_audio_analysis(source_id)


def render_rfa_visualisation() -> None:
    section_header(
        "RFA Visualisation",
        "AM/FM rhythm spectrograms and pitch contour computed by the original project functions.",
    )
    analysis = st.session_state.get("rfa_analysis")
    if analysis is None:
        st.info("Analyze a WAV in Voice Studio first; no example or synthetic spectrogram is shown.")
        return

    st.caption(
        f"Showing selected speech from {st.session_state.get('rfa_audio_name', 'uploaded WAV')} "
        f"({analysis.segment_count} segment(s), {analysis.metadata.duration_seconds:.2f}s)."
    )
    columns = st.columns(2)
    columns[0].plotly_chart(
        _spectrogram_figure(
            "AM rhythm spectrogram",
            analysis.am_magnitude,
            analysis.am_frequency,
            analysis.metadata.duration_seconds,
        ),
        use_container_width=True,
    )
    columns[1].plotly_chart(
        _spectrogram_figure(
            "FM rhythm spectrogram",
            analysis.fm_magnitude,
            analysis.fm_frequency,
            analysis.metadata.duration_seconds,
        ),
        use_container_width=True,
    )
    columns = st.columns(2)
    columns[0].plotly_chart(
        _line_figure(
            "AM amplitude envelope",
            analysis.envelope_time,
            analysis.envelope,
            "Time (seconds)",
            "Normalized envelope",
            "#55c2a3",
        ),
        use_container_width=True,
    )
    columns[1].plotly_chart(
        _line_figure(
            "FM fundamental-frequency contour",
            analysis.f0_time,
            analysis.f0_hz,
            "Time (seconds)",
            "F0 (Hz)",
            "#f2a65a",
        ),
        use_container_width=True,
    )
    st.caption(
        "AM/FM heatmaps use the rhythm-spectrogram arrays generated by "
        "SpeechProject’s RFA functions, not a generic audio spectrogram."
    )


def render_ai_analysis() -> None:
    section_header(
        "AI Analysis",
        "Saved global explanations for the selected Decision Tree configuration.",
    )
    st.write("**Selected model:** DT · combined · DCT 4 · R-form 4")
    st.write(f"**Artifact folder:** `{SELECTED_MODEL_DIR}`")
    st.warning(
        "These SHAP plots summarize the saved test set. They are not a "
        "patient-specific explanation for an uploaded recording."
    )
    left, right = st.columns(2)
    for column, path, label in (
        (left, SELECTED_DT_SHAP_BAR, "Global SHAP bar plot"),
        (right, SELECTED_DT_SHAP_BEESWARM, "Global SHAP beeswarm plot"),
    ):
        column.markdown(f"### {label}")
        if path.is_file():
            column.image(str(path), use_container_width=True)
        else:
            column.error(f"Saved plot is missing: {path}")
    st.caption(
        "No SHAP values are computed for an upload. Doing so requires an "
        "explicit per-input explanation workflow and validation."
    )


def _metric_cards(row: pd.Series, model_name: str) -> None:
    st.markdown(f"### Best saved {model_name} configuration")
    columns = st.columns(4)
    for column, label, metric in zip(
        columns,
        ("Accuracy", "Precision", "Recall", "F1-score"),
        ("test_Accuracy", "test_Precision", "test_Recall", "test_F1-score"),
    ):
        column.metric(label, f"{row[metric]:.1%}")
    st.caption(
        f"{row['feat_set']} features · DCT {int(row['dct_num'])} · "
        f"R-form {int(row['num_R_form'])}"
    )


def render_model_performance() -> None:
    section_header(
        "Model Performance",
        "Explore the actual saved classification results for all configurations.",
    )
    results = load_saved_results()
    if results is None:
        return
    dt_results, svc_results = results
    dt_best = best_configuration(dt_results)
    svc_best = best_configuration(svc_results)

    st.warning(
        "The 75 configurations were compared using the test set. Selecting a "
        "winner from those test scores can produce an optimistic estimate; "
        "treat this as exploratory research, not an unbiased clinical benchmark."
    )
    first, second = st.columns(2)
    with first:
        _metric_cards(dt_best, "Decision Tree")
    with second:
        _metric_cards(svc_best, "SVC")

    compare = pd.DataFrame(
        {
            "Classifier": ["Decision Tree", "SVC"],
            "Best test accuracy": [
                float(dt_best["test_Accuracy"]),
                float(svc_best["test_Accuracy"]),
            ],
        }
    )
    chart = go.Figure(
        data=[
            go.Bar(
                x=compare["Classifier"],
                y=compare["Best test accuracy"],
                marker_color=["#4287f5", "#36b6a1"],
                text=[f"{value:.1%}" for value in compare["Best test accuracy"]],
                textposition="outside",
            )
        ]
    )
    chart.update_layout(
        title="Best saved test accuracy (exploratory comparison)",
        yaxis={"title": "Accuracy", "tickformat": ".0%", "range": [0, 1]},
        template="plotly_dark",
        height=380,
    )
    st.plotly_chart(chart, use_container_width=True)

    selected_model = st.selectbox("Show configuration table", ["Decision Tree", "SVC"])
    table = dt_results if selected_model == "Decision Tree" else svc_results
    st.dataframe(
        table.loc[:, [
            "feat_set",
            "dct_num",
            "num_R_form",
            "test_Accuracy",
            "test_Precision",
            "test_Recall",
            "test_F1-score",
            "test_TN",
            "test_FP",
            "test_FN",
            "test_TP",
        ]].sort_values("test_Accuracy", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Saved DT confusion counts")
    matrix = confusion_matrix_from_row(dt_best)
    labels = ["ad (encoded 0)", "cn (encoded 1)"]
    confusion_plot = go.Figure(
        data=[
            go.Heatmap(
                z=matrix,
                x=[f"Predicted {label}" for label in labels],
                y=[f"Actual {label}" for label in labels],
                text=matrix,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        ]
    )
    confusion_plot.update_layout(
        title="Saved best-DT test confusion matrix",
        template="plotly_dark",
        height=360,
    )
    st.plotly_chart(confusion_plot, use_container_width=True)
    st.caption(
        "Training uses LabelEncoder on `ad` and `cn`; the conventional sorted "
        "mapping is ad=0, cn=1. The saved metric function treats encoded class "
        "1 as positive, so its precision/recall are for cn. Verify class mapping "
        "against the saved model before quoting class-specific metrics."
    )

    st.divider()
    st.markdown("### MMSE regression results")
    st.caption(
        "These are separate saved score-estimation experiments, not outputs of "
        "the diagnosis classifier and not predictions for an uploaded recording."
    )
    try:
        regression_results = load_regression_results()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not load saved MMSE regression tables: {exc}")
        return

    regression_columns = st.columns(4)
    for column, (label, frame) in zip(
        regression_columns,
        regression_results.items(),
    ):
        best = best_regression_configuration(frame)
        column.metric(f"{label} best MAE", f"{best['test_mae']:.3f}")
        column.caption(
            f"RMSE {best['test_rmse']:.3f} · R² {best['test_r2']:.3f} · "
            f"{best['feat_set']}, DCT {int(best['dct_num'])}, "
            f"R-form {int(best['num_R_form'])}"
        )

    regression_choice = st.selectbox(
        "Explore saved MMSE configurations",
        list(regression_results),
    )
    regression_frame = regression_results[regression_choice]
    st.dataframe(
        regression_frame.loc[
            :,
            [
                "feat_set",
                "dct_num",
                "num_R_form",
                "test_mae",
                "test_rmse",
                "test_r2",
                "test_pearson",
            ],
        ].sort_values("test_mae", ascending=True),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    with st.sidebar:
        st.markdown("## 🎙️ RHYTHM-Lab")
        st.caption("AM/FM speech rhythm research")
        section = st.radio(
            "Navigate",
            [
                "Home / Overview",
                "Voice Studio",
                "RFA Visualisation",
                "AI Analysis",
                "Model Performance",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Research prototype · not for diagnosis")

    if section == "Home / Overview":
        render_overview()
    elif section == "Voice Studio":
        render_voice_studio()
    elif section == "RFA Visualisation":
        render_rfa_visualisation()
    elif section == "AI Analysis":
        render_ai_analysis()
    else:
        render_model_performance()


if __name__ == "__main__":
    main()
