import json
import pickle
from datetime import datetime
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Model

st.set_page_config(
    page_title="NeuroVocal-AI // Acoustic Oscilloscope",
    page_icon="NV",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# Hardware Bio-Acoustic Oscilloscope Aesthetic (No Image Icons)
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    :root {
        --os-bg: #09090b;
        --os-panel: #111114;
        --os-panel-2: #18181b;
        --os-line: #27272a;
        --os-amber: #ffb000;
        --os-mint: #22c55e;
        --os-red: #ef4444;
        --os-text: #fafafa;
        --os-muted: #a1a1aa;
    }

    html, body, [class*="css"] {
        font-family: 'Outfit', system-ui, sans-serif;
        color: var(--os-text);
    }

    .stApp {
        background-color: var(--os-bg);
        background-image:
            linear-gradient(to right, rgba(255, 176, 0, 0.03) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(255, 176, 0, 0.03) 1px, transparent 1px);
        background-size: 40px 40px;
        color: var(--os-text);
    }

    section[data-testid="stSidebar"] {
        background-color: #0c0c0e;
        border-right: 1px solid var(--os-line);
    }

    /* Animated CSS Equalizer Emblem (Zero Image Icons) */
    .nv-eq-box {
        border: 1px solid var(--os-line);
        background: var(--os-panel);
        padding: 1rem 1.1rem;
        border-radius: 4px;
        margin-bottom: 1.2rem;
    }

    .nv-eq-bars {
        display: flex;
        align-items: flex-end;
        gap: 4px;
        height: 22px;
        margin-bottom: 0.65rem;
    }

    .nv-eq-bars span {
        display: block;
        width: 4px;
        background: var(--os-amber);
        border-radius: 1px;
        animation: eqPulse 1.2s ease-in-out infinite;
    }

    .nv-eq-bars span:nth-child(2) { animation-delay: 0.15s; height: 65%; }
    .nv-eq-bars span:nth-child(3) { animation-delay: 0.30s; height: 100%; }
    .nv-eq-bars span:nth-child(4) { animation-delay: 0.45s; height: 45%; }
    .nv-eq-bars span:nth-child(5) { animation-delay: 0.60s; height: 85%; }
    .nv-eq-bars span:nth-child(6) { animation-delay: 0.25s; height: 55%; }
    .nv-eq-bars span:nth-child(7) { animation-delay: 0.50s; height: 90%; }
    .nv-eq-bars span:nth-child(8) { animation-delay: 0.10s; height: 40%; }

    @keyframes eqPulse {
        0%, 100% { transform: scaleY(0.35); opacity: 0.65; }
        50% { transform: scaleY(1); opacity: 1; }
    }

    .nv-sb-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.95rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: var(--os-text);
    }

    .nv-sb-sub {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        color: var(--os-amber);
        letter-spacing: 0.12em;
    }

    /* Hardware Header Strip */
    .nv-rack-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        padding: 0.65rem 1rem;
        background: var(--os-panel);
        border: 1px solid var(--os-line);
        border-left: 3px solid var(--os-amber);
        border-radius: 4px;
        margin-bottom: 1.2rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        letter-spacing: 0.08em;
    }

    .nv-status-chip {
        color: var(--os-mint);
        border: 1px solid rgba(34, 197, 94, 0.35);
        background: rgba(34, 197, 94, 0.08);
        padding: 0.2rem 0.6rem;
        border-radius: 2px;
    }

    /* Crosshair Console Hero */
    .nv-console-hero {
        position: relative;
        background: var(--os-panel);
        border: 1px solid var(--os-line);
        border-radius: 4px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.4rem;
    }

    .nv-console-hero::before,
    .nv-console-hero::after {
        content: "+";
        position: absolute;
        font-family: 'IBM Plex Mono', monospace;
        color: var(--os-amber);
        font-size: 0.85rem;
        line-height: 1;
    }

    .nv-console-hero::before { top: 8px; left: 10px; }
    .nv-console-hero::after { bottom: 8px; right: 10px; }

    .nv-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: var(--os-amber);
        letter-spacing: 0.14em;
        margin-bottom: 0.55rem;
    }

    .nv-console-hero h1 {
        font-family: 'Outfit', sans-serif;
        font-size: clamp(1.9rem, 3.5vw, 2.7rem);
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--os-text);
        margin: 0 0 0.5rem 0;
    }

    .nv-console-hero p {
        color: var(--os-muted);
        font-size: 0.98rem;
        margin: 0;
        max-width: 740px;
    }

    .nv-module {
        background: var(--os-panel);
        border: 1px solid var(--os-line);
        border-radius: 4px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }

    .nv-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: var(--os-muted);
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    .nv-val {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--os-text);
        margin-top: 0.25rem;
    }

    .nv-tag-low,
    .nv-tag-mod,
    .nv-tag-high {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 2px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.06em;
    }

    .nv-tag-low {
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid var(--os-mint);
        color: var(--os-mint);
    }

    .nv-tag-mod {
        background: rgba(255, 176, 0, 0.12);
        border: 1px solid var(--os-amber);
        color: var(--os-amber);
    }

    .nv-tag-high {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid var(--os-red);
        color: #fca5a5;
    }

    .stButton > button {
        border: 1px solid var(--os-amber) !important;
        border-radius: 3px !important;
        background: rgba(255, 176, 0, 0.12) !important;
        color: var(--os-amber) !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-weight: 600 !important;
        font-size: 0.78rem !important;
        letter-spacing: 0.06em !important;
        transition: background-color 0.15s ease !important;
    }

    .stButton > button:hover {
        background: var(--os-amber) !important;
        color: #09090b !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid var(--os-line);
        padding-bottom: 6px;
    }

    .stTabs [data-baseweb="tab"] {
        background: var(--os-panel);
        border: 1px solid var(--os-line);
        border-radius: 3px;
        color: var(--os-muted);
        padding: 7px 14px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.76rem;
    }

    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        border-color: var(--os-amber);
        color: var(--os-amber);
        background: rgba(255, 176, 0, 0.08);
    }

    div[data-testid="stMetric"] {
        background: var(--os-panel);
        border: 1px solid var(--os-line);
        border-radius: 4px;
        padding: 0.85rem 1rem;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 1.15rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_prediction_model():
    """Load the pickled Bi-LSTM + Attention model state and scaler."""
    try:
        model_path = Path("models/best_parkinsons_model.pkl")
        if not model_path.exists():
            st.error("Model file not found at `models/best_parkinsons_model.pkl`.")
            return None, None

        with open(model_path, "rb") as f:
            model_state = pickle.load(f)

        model = Model.from_config(model_state["model_config"])
        model.set_weights(model_state["model_weights"])
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(),
                tf.keras.metrics.Precision(),
                tf.keras.metrics.Recall(),
            ],
        )
        return model, model_state["scaler"]
    except Exception as exc:
        st.error(f"Error loading model: {exc}")
        return None, None


def extract_features(audio_source):
    """Extract 36 acoustic & engineered vocal biomarkers from an audio file."""
    try:
        y, sr = librosa.load(audio_source, sr=22050)
        if len(y) == 0:
            raise ValueError("Uploaded audio contains no samples.")

        f0, _, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
        )
        f0 = f0[~np.isnan(f0)]
        if len(f0) == 0:
            f0_mean, f0_std, f0_min = 0.0, 0.0, 0.0
        else:
            f0_mean = float(np.mean(f0))
            f0_std = float(np.std(f0))
            f0_min = float(np.min(f0))

        y_trimmed = y[y != 0]
        if len(y_trimmed) < 6:
            raise ValueError("Audio clip is too short or silent for perturbation analysis.")

        amp_mean = float(np.mean(np.abs(y_trimmed))) + 1e-10
        jitter_abs = float(np.mean(np.abs(np.diff(y_trimmed))))
        jitter_rel = jitter_abs / amp_mean
        rap = float(np.mean(np.abs(np.diff(y_trimmed, n=3))))
        ppq = float(np.mean(np.abs(np.diff(y_trimmed, n=5))))
        shimmer_abs = float(np.mean(np.abs(np.diff(np.abs(y_trimmed)))))
        shimmer_rel = shimmer_abs / amp_mean
        apq3 = float(np.mean(np.abs(np.diff(np.abs(y_trimmed), n=3))))
        apq5 = float(np.mean(np.abs(np.diff(np.abs(y_trimmed), n=5))))

        hnr = float(np.mean(librosa.feature.rms(y=y)))
        nhr = 1.0 / (hnr + 1e-10)

        spec_cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        spec_bw = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
        spec_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0]))

        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=14)
        mfcc_means = np.mean(mfccs[1:], axis=1)

        # Engineered composite biomarkers
        voice_instability = jitter_rel * shimmer_rel
        frequency_variations = float(np.max(f0) / (np.min(f0) + 1e-10)) if len(f0) > 0 else 0.0
        amplitude_perturbation = (apq3 + apq5) / 2.0
        combined_jitter = float(np.mean([jitter_rel, rap, ppq]))
        combined_shimmer = float(np.mean([shimmer_rel, apq3, apq5]))
        signal_stability = hnr / (nhr + 1e-10)
        shimmer_to_jitter_ratio = combined_shimmer / (combined_jitter + 1e-10)

        features = np.array(
            [
                f0_mean, f0_std, f0_min,
                jitter_abs, jitter_rel, rap, ppq,
                shimmer_abs, shimmer_rel, apq3, apq5,
                hnr, nhr,
                spec_cent, spec_bw, spec_rolloff,
                *mfcc_means,
                voice_instability,
                frequency_variations,
                amplitude_perturbation,
                combined_jitter,
                combined_shimmer,
                signal_stability,
                shimmer_to_jitter_ratio,
            ],
            dtype=np.float64,
        )

        feature_names = (
            [
                "f0_mean", "f0_std", "f0_min",
                "jitter_abs", "jitter_rel", "rap", "ppq",
                "shimmer_abs", "shimmer_rel", "apq3", "apq5",
                "hnr", "nhr",
                "spec_cent", "spec_bw", "spec_rolloff",
            ]
            + [f"mfcc_{i}" for i in range(1, 14)]
            + [
                "voice_instability",
                "frequency_variations",
                "amplitude_perturbation",
                "combined_jitter",
                "combined_shimmer",
                "signal_stability",
                "shimmer_to_jitter_ratio",
            ]
        )

        feature_map = {name: float(val) for name, val in zip(feature_names, features)}
        return features.reshape(1, -1), y, sr, feature_map
    except Exception as exc:
        st.error(f"Error processing audio: {exc}")
        return None, None, None, None


def plot_waveform_and_features(y, sr):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), facecolor="#09090b")
    for ax in axes:
        ax.set_facecolor("#111114")
        for spine in ax.spines.values():
            spine.set_color("#27272a")

    librosa.display.waveshow(y, sr=sr, color="#ffb000", ax=axes[0])
    axes[0].set_title("CH-01 // TIME-DOMAIN WAVEFORM", color="#fafafa", fontsize=10, fontweight="bold", family="monospace")
    axes[0].grid(True, alpha=0.18, color="#52525b")

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
    librosa.display.specshow(
        librosa.power_to_db(mel_spec, ref=np.max),
        y_axis="mel",
        x_axis="time",
        cmap="inferno",
        ax=axes[1],
    )
    axes[1].set_title("CH-02 // MEL-FREQUENCY SPECTROGRAM (dB)", color="#fafafa", fontsize=10, fontweight="bold", family="monospace")

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", cmap="cividis", ax=axes[2])
    axes[2].set_title("CH-03 // HARMONIC CHROMAGRAM", color="#fafafa", fontsize=10, fontweight="bold", family="monospace")

    plt.tight_layout()
    return fig


def create_gauge_chart(probability: float, threshold: float):
    pct = probability * 100.0
    bar_color = "#ef4444" if probability > max(threshold, 0.75) else ("#ffb000" if probability > threshold else "#22c55e")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": "#fafafa", "family": "IBM Plex Mono"}},
            title={"text": "PD SCREENING PROBABILITY", "font": {"size": 13, "color": "#a1a1aa", "family": "IBM Plex Mono"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#71717a"},
                "bar": {"color": bar_color},
                "bgcolor": "#111114",
                "borderwidth": 1,
                "bordercolor": "#27272a",
                "steps": [
                    {"range": [0, 35], "color": "rgba(34, 197, 94, 0.12)"},
                    {"range": [35, 70], "color": "rgba(255, 176, 0, 0.12)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.12)"},
                ],
                "threshold": {
                    "line": {"color": "#fafafa", "width": 2},
                    "thickness": 0.85,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=285,
        margin=dict(l=28, r=28, t=45, b=10),
        paper_bgcolor="#111114",
        plot_bgcolor="#111114",
        font=dict(color="#fafafa"),
    )
    return fig


def create_biomarker_chart(feature_map: dict):
    labels = [
        "F0 MEAN (Hz)",
        "JITTER (REL x100)",
        "SHIMMER (REL x100)",
        "HNR (RMS x100)",
        "INSTABILITY (x1000)",
        "FREQ VARIATION",
    ]
    raw_vals = [
        feature_map["f0_mean"],
        feature_map["jitter_rel"] * 100.0,
        feature_map["shimmer_rel"] * 100.0,
        feature_map["hnr"] * 100.0,
        feature_map["voice_instability"] * 1000.0,
        feature_map["frequency_variations"],
    ]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=raw_vals,
            orientation="h",
            marker=dict(color="#ffb000"),
            text=[f"{v:.3f}" for v in raw_vals],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="EXTRACTED VOCAL BIOMARKER MAGNITUDE",
        xaxis_title="SCALED VALUE",
        template="plotly_dark",
        paper_bgcolor="#111114",
        plot_bgcolor="#09090b",
        font=dict(color="#fafafa", family="IBM Plex Mono"),
        height=370,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def main():
    if "mic_key" not in st.session_state:
        st.session_state.mic_key = 0

    sample_dir = Path("audio_samples")
    sample_files = sorted(sample_dir.glob("*.wav")) if sample_dir.exists() else []

    with st.sidebar:
        st.markdown(
            """
            <div class="nv-eq-box">
                <div class="nv-eq-bars">
                    <span style="height:40%"></span><span></span><span></span><span></span>
                    <span></span><span></span><span></span><span></span>
                </div>
                <div class="nv-sb-title">NEUROVOCAL.AI</div>
                <div class="nv-sb-sub">OSCILLOSCOPE // UNIT 01</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### TELEMETRY CONTROLS")
        confidence_threshold = st.slider(
            "Detection Threshold",
            0.10,
            0.90,
            0.50,
            0.05,
            help="Probability cutoff for flagging vocal PD indicators.",
        )
        show_technical = st.checkbox("Show 36-Biomarker Table", True)

        st.markdown("---")
        st.markdown("#### SAMPLE AUDIO BANK")
        selected_sample = st.selectbox(
            "Load clinical .wav sample",
            options=["None"] + [f.name for f in sample_files],
            help="Test immediately without uploading your own file.",
        )

        st.markdown("---")
        st.caption(
            "Research & screening aid only. Not a substitute for formal neurological evaluation."
        )

    st.markdown(
        """
        <div class="nv-rack-header">
            <span>SYS // BI-LSTM + MULTI-HEAD ATTENTION ENGINE</span>
            <span class="nv-status-chip">SIGNAL READY • 36-D DSP</span>
        </div>
        <div class="nv-console-hero">
            <div class="nv-kicker">BIO-ACOUSTIC TELEMETRY CONSOLE</div>
            <h1>Non-Invasive Parkinson's Voice Analyzer</h1>
            <p>
                Capture sustained vowel phonation directly in-browser, upload a .wav/.mp3 recording,
                or load a validated clinical sample for real-time vocal biomarker telemetry.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_col1, input_col2 = st.columns([1.15, 1])
    with input_col1:
        uploaded_file = st.file_uploader(
            "UPLOAD AUDIO (.WAV / .MP3)",
            type=["wav", "mp3"],
            help="Recommended: sustained vowel ('aaah') for 5-10 seconds in a quiet room.",
        )
    with input_col2:
        recorded_audio = st.audio_input(
            "LIVE MICROPHONE CAPTURE",
            key=f"mic_recorder_{st.session_state.mic_key}",
        )
        if recorded_audio is not None:
            if st.button("DELETE RECORDING & RETRY", use_container_width=True):
                st.session_state.mic_key += 1
                st.rerun()

    audio_source = None
    source_name = None
    if recorded_audio is not None:
        audio_source = recorded_audio
        source_name = "live_microphone_recording.wav"
    elif uploaded_file is not None:
        audio_source = uploaded_file
        source_name = uploaded_file.name
    elif selected_sample != "None":
        sample_path = sample_dir / selected_sample
        if sample_path.exists():
            audio_source = str(sample_path)
            source_name = selected_sample

    if audio_source is not None:
        st.audio(audio_source)
        with st.spinner("Extracting 36 vocal biomarkers & running Attention-BiLSTM inference..."):
            features, y, sr, feature_map = extract_features(audio_source)

        if features is not None:
            model, scaler = load_prediction_model()
            if model is not None:
                features_scaled = scaler.transform(features)
                features_reshaped = features_scaled.reshape(1, 1, -1)
                prediction = float(model.predict(features_reshaped, verbose=0)[0][0])

                if prediction > max(confidence_threshold, 0.80):
                    risk_label = "HIGH RISK INDICATORS"
                    badge_cls = "nv-tag-high"
                elif prediction > confidence_threshold:
                    risk_label = "MODERATE INDICATORS"
                    badge_cls = "nv-tag-mod"
                else:
                    risk_label = "LOW RISK / HEALTHY RANGE"
                    badge_cls = "nv-tag-low"

                col1, col2 = st.columns([1.05, 1])
                with col1:
                    st.markdown(
                        f"""
                        <div class="nv-module">
                            <div class="nv-label">VERDICT // {source_name}</div>
                            <div style="margin: 0.75rem 0;">
                                <span class="{badge_cls}">{risk_label}</span>
                            </div>
                            <div class="nv-label">CONFIDENCE SCORE</div>
                            <div class="nv-val">{prediction:.2%}</div>
                            <p style="color:#a1a1aa; font-family:'IBM Plex Mono', monospace; font-size:0.78rem; margin-top:0.75rem;">
                                THRESHOLD: {confidence_threshold:.0%} | DUR: {len(y)/sr:.2f}s | SR: {sr} Hz
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Mean F0", f"{feature_map['f0_mean']:.1f} Hz")
                    m2.metric("Rel. Jitter", f"{feature_map['jitter_rel']:.4f}")
                    m3.metric("Rel. Shimmer", f"{feature_map['shimmer_rel']:.4f}")

                with col2:
                    st.plotly_chart(create_gauge_chart(prediction, confidence_threshold), use_container_width=True)

                tabs = st.tabs(["CH-01 // ACOUSTIC DSP", "CH-02 // BIOMARKERS", "CH-03 // CLINICAL DOSSIER"])

                with tabs[0]:
                    st.pyplot(plot_waveform_and_features(y, sr))

                with tabs[1]:
                    st.plotly_chart(create_biomarker_chart(feature_map), use_container_width=True)
                    if show_technical:
                        df_bio = pd.DataFrame(
                            [{"Biomarker": k, "Value": round(v, 6)} for k, v in feature_map.items()]
                        )
                        st.dataframe(df_bio, use_container_width=True, height=320)

                with tabs[2]:
                    report_payload = {
                        "generated_at": datetime.utcnow().isoformat() + "Z",
                        "audio_source": source_name,
                        "pd_probability": round(prediction, 4),
                        "threshold": confidence_threshold,
                        "risk_classification": risk_label,
                        "duration_seconds": round(len(y) / sr, 2),
                        "sample_rate_hz": sr,
                        "biomarkers": {k: round(v, 6) for k, v in feature_map.items()},
                    }
                    st.json(report_payload)
                    st.download_button(
                        "EXPORT CLINICAL DOSSIER (JSON)",
                        data=json.dumps(report_payload, indent=2),
                        file_name=f"neurovocal_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                    )
    else:
        st.info("Upload a .wav/.mp3 file, record live above, or load a clinical sample from the sidebar.")
        c1, c2, c3 = st.columns(3)
        c1.markdown(
            """
            <div class="nv-module">
                <div class="nv-label">STAGE 01 // CAPTURE</div>
                <div class="nv-val" style="font-size:1.25rem;">Sustained /a/</div>
                <p style="color:#a1a1aa; font-size:0.88rem; margin-top:0.45rem;">
                    Hold a steady vowel for 5-10s in a quiet room, 6-8 inches from the mic.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            """
            <div class="nv-module">
                <div class="nv-label">STAGE 02 // EXTRACT</div>
                <div class="nv-val" style="font-size:1.25rem;">36 Biomarkers</div>
                <p style="color:#a1a1aa; font-size:0.88rem; margin-top:0.45rem;">
                    Computes F0 pitch, Jitter, Shimmer, HNR/NHR, MFCCs, and instability ratios.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c3.markdown(
            """
            <div class="nv-module">
                <div class="nv-label">STAGE 03 // INFERENCE</div>
                <div class="nv-val" style="font-size:1.25rem;">Attn Bi-LSTM</div>
                <p style="color:#a1a1aa; font-size:0.88rem; margin-top:0.45rem;">
                    Evaluates temporal micro-tremors and outputs an exportable JSON dossier.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#71717a; font-family:IBM Plex Mono, monospace; font-size:0.74rem;'>"
        "NEUROVOCAL.AI // HARDWARE BIO-ACOUSTIC ANALYZER • "
        "<a href='https://github.com/akshaanxh' target='_blank' style='color:#ffb000;'>@akshaanxh</a>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
