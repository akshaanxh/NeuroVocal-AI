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
    page_title="NeuroVocal-AI | Clinical Bio-Acoustic Lab",
    page_icon="NV",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# Swiss Clinical Lab & Oscilloscope Aesthetic (No Image Icons)
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Syne:wght@700;800&display=swap');

    :root {
        --lab-bg: #f4efe6;
        --lab-surface: #fffdf9;
        --lab-surface-alt: #ebe3d5;
        --lab-ink: #141414;
        --lab-muted: #57534e;
        --lab-crimson: #e11d48;
        --lab-cobalt: #1d4ed8;
        --lab-emerald: #059669;
        --lab-amber: #d97706;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
        color: var(--lab-ink);
    }

    .stApp {
        background-color: var(--lab-bg);
        background-image:
            linear-gradient(to right, rgba(20, 20, 20, 0.05) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(20, 20, 20, 0.05) 1px, transparent 1px);
        background-size: 28px 28px;
        color: var(--lab-ink);
    }

    section[data-testid="stSidebar"] {
        background-color: var(--lab-surface);
        border-right: 2px solid var(--lab-ink);
    }

    section[data-testid="stSidebar"] * {
        color: var(--lab-ink);
    }

    .nv-sidebar-brand {
        background: var(--lab-ink);
        color: #fffdf9 !important;
        padding: 1rem 1.1rem;
        border-radius: 12px;
        border: 2px solid var(--lab-ink);
        box-shadow: 4px 4px 0 var(--lab-crimson);
        margin-bottom: 1.25rem;
    }

    .nv-sidebar-brand .nv-sb-code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.12em;
        color: #fda4af !important;
        display: block;
        margin-bottom: 0.25rem;
    }

    .nv-sidebar-brand .nv-sb-title {
        font-family: 'Syne', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
        color: #fffdf9 !important;
        letter-spacing: -0.02em;
    }

    .nv-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        padding: 0.75rem 1.2rem;
        background: var(--lab-surface);
        border: 2px solid var(--lab-ink);
        border-radius: 14px;
        box-shadow: 4px 4px 0 var(--lab-ink);
        margin-bottom: 1.4rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 700;
    }

    .nv-pill-live {
        background: #dcfce7;
        color: #14532d;
        border: 1.5px solid var(--lab-ink);
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
    }

    .nv-hero {
        background: var(--lab-surface);
        border: 2px solid var(--lab-ink);
        border-radius: 18px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        box-shadow: 6px 6px 0 var(--lab-ink);
    }

    .nv-kicker {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        background: var(--lab-surface-alt);
        color: var(--lab-ink);
        border: 1.5px solid var(--lab-ink);
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.85rem;
    }

    .nv-hero h1 {
        font-family: 'Syne', sans-serif;
        font-size: clamp(1.9rem, 3.6vw, 2.85rem);
        font-weight: 800;
        line-height: 1.06;
        letter-spacing: -0.03em;
        color: var(--lab-ink);
        margin: 0 0 0.7rem 0;
    }

    .nv-hero-mark {
        background: var(--lab-crimson);
        color: #ffffff;
        padding: 0.05rem 0.55rem 0.15rem;
        border: 2px solid var(--lab-ink);
        border-radius: 10px;
        display: inline-block;
    }

    .nv-hero p {
        color: var(--lab-muted);
        font-size: 1.02rem;
        line-height: 1.6;
        margin: 0;
        max-width: 760px;
    }

    .nv-card {
        background: var(--lab-surface);
        border: 2px solid var(--lab-ink);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 5px 5px 0 var(--lab-ink);
    }

    .nv-stat-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--lab-muted);
        text-transform: uppercase;
        letter-spacing: 0.09em;
    }

    .nv-stat-value {
        font-family: 'Syne', sans-serif;
        font-size: 1.85rem;
        font-weight: 800;
        color: var(--lab-ink);
        margin-top: 0.25rem;
    }

    .nv-badge-low,
    .nv-badge-mod,
    .nv-badge-high {
        display: inline-block;
        padding: 0.38rem 0.9rem;
        border-radius: 999px;
        border: 2px solid var(--lab-ink);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        box-shadow: 2px 2px 0 var(--lab-ink);
    }

    .nv-badge-low {
        background: #a7f3d0;
        color: #064e3b;
    }

    .nv-badge-mod {
        background: #fde68a;
        color: #78350f;
    }

    .nv-badge-high {
        background: #fecdd3;
        color: #881337;
    }

    .stButton > button {
        border: 2px solid var(--lab-ink) !important;
        border-radius: 10px !important;
        background: var(--lab-crimson) !important;
        color: #ffffff !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        box-shadow: 3px 3px 0 var(--lab-ink) !important;
        transition: transform 0.12s ease, box-shadow 0.12s ease !important;
    }

    .stButton > button:hover {
        transform: translate(-1px, -1px) !important;
        box-shadow: 4px 4px 0 var(--lab-ink) !important;
    }

    .stButton > button:active {
        transform: translate(1px, 1px) !important;
        box-shadow: 1px 1px 0 var(--lab-ink) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        margin-bottom: 0.75rem;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: var(--lab-surface);
        border: 2px solid var(--lab-ink);
        border-radius: 10px;
        color: var(--lab-ink);
        padding: 8px 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 700;
    }

    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        background-color: var(--lab-ink);
        color: #fffdf9;
        box-shadow: 3px 3px 0 var(--lab-crimson);
    }

    div[data-testid="stMetric"] {
        background: var(--lab-surface);
        border: 2px solid var(--lab-ink);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 3px 3px 0 var(--lab-ink);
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
    plt.style.use("default")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), facecolor="#fffdf9")
    for ax in axes:
        ax.set_facecolor("#f4efe6")
        for spine in ax.spines.values():
            spine.set_color("#141414")
            spine.set_linewidth(1.4)

    librosa.display.waveshow(y, sr=sr, color="#1d4ed8", ax=axes[0])
    axes[0].set_title("Acoustic Waveform (Time Domain)", color="#141414", fontsize=11, fontweight="bold")
    axes[0].grid(True, alpha=0.25, color="#57534e")

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
    librosa.display.specshow(
        librosa.power_to_db(mel_spec, ref=np.max),
        y_axis="mel",
        x_axis="time",
        cmap="inferno",
        ax=axes[1],
    )
    axes[1].set_title("Mel-Frequency Spectrogram (dB)", color="#141414", fontsize=11, fontweight="bold")

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", cmap="viridis", ax=axes[2])
    axes[2].set_title("Harmonic Chromagram Profile", color="#141414", fontsize=11, fontweight="bold")

    plt.tight_layout()
    return fig


def create_gauge_chart(probability: float, threshold: float):
    pct = probability * 100.0
    bar_color = "#e11d48" if probability > max(threshold, 0.75) else ("#d97706" if probability > threshold else "#059669")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": "#141414", "family": "Syne"}},
            title={"text": "PD Screening Probability", "font": {"size": 15, "color": "#57534e"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#141414"},
                "bar": {"color": bar_color},
                "bgcolor": "#f4efe6",
                "borderwidth": 2,
                "bordercolor": "#141414",
                "steps": [
                    {"range": [0, 35], "color": "#d1fae5"},
                    {"range": [35, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#ffe4e6"},
                ],
                "threshold": {
                    "line": {"color": "#1d4ed8", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=290,
        margin=dict(l=28, r=28, t=45, b=10),
        paper_bgcolor="#fffdf9",
        plot_bgcolor="#fffdf9",
        font=dict(color="#141414"),
    )
    return fig


def create_biomarker_chart(feature_map: dict):
    labels = [
        "F0 Mean (Hz)",
        "Jitter (Rel x100)",
        "Shimmer (Rel x100)",
        "HNR (RMS x100)",
        "Instability (x1000)",
        "Freq Variation",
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
            marker=dict(
                color=["#1d4ed8", "#d97706", "#e11d48", "#059669", "#7c3aed", "#0284c7"],
                line=dict(color="#141414", width=1.5),
            ),
            text=[f"{v:.3f}" for v in raw_vals],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Extracted Vocal Biomarker Magnitude",
        xaxis_title="Scaled Metric Value",
        paper_bgcolor="#fffdf9",
        plot_bgcolor="#f4efe6",
        font=dict(color="#141414"),
        height=380,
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
            <div class="nv-sidebar-brand">
                <span class="nv-sb-code">LAB CONSOLE // 01</span>
                <span class="nv-sb-title">NEUROVOCAL.AI</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Telemetry Controls")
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
        st.markdown("### Quick Sample Audio")
        selected_sample = st.selectbox(
            "Load a clinical .wav sample",
            options=["None"] + [f.name for f in sample_files],
            help="Test immediately without uploading your own file.",
        )

        st.markdown("---")
        st.caption(
            "Research & screening aid only. Not a substitute for formal neurological evaluation."
        )

    st.markdown(
        """
        <div class="nv-topbar">
            <span>NEUROVOCAL.AI // CLINICAL BIO-ACOUSTIC LAB</span>
            <span class="nv-pill-live">MODEL READY • 36-D BIOMARKERS</span>
        </div>
        <div class="nv-hero">
            <div class="nv-kicker">BI-LSTM + MULTI-HEAD ATTENTION // VOCAL DYSPHONIA SCREENING</div>
            <h1>Voice biomarker lab, <span class="nv-hero-mark">precision built.</span></h1>
            <p>
                Upload a sustained phonation clip, record live in-browser with instant delete-and-retry,
                or load a clinical sample to inspect 36 acoustic biomarkers and export a screening dossier.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_col1, input_col2 = st.columns([1.15, 1])
    with input_col1:
        uploaded_file = st.file_uploader(
            "Upload Voice Recording (.wav or .mp3)",
            type=["wav", "mp3"],
            help="Recommended: sustained vowel ('aaah') for 5-10 seconds in a quiet room.",
        )
    with input_col2:
        recorded_audio = st.audio_input(
            "Or Record Sustained Vowel Live",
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
                    badge_cls = "nv-badge-high"
                elif prediction > confidence_threshold:
                    risk_label = "MODERATE INDICATORS"
                    badge_cls = "nv-badge-mod"
                else:
                    risk_label = "LOW RISK / HEALTHY RANGE"
                    badge_cls = "nv-badge-low"

                col1, col2 = st.columns([1.05, 1])
                with col1:
                    st.markdown(
                        f"""
                        <div class="nv-card">
                            <div class="nv-stat-label">SCREENING VERDICT // {source_name}</div>
                            <div style="margin: 0.75rem 0;">
                                <span class="{badge_cls}">{risk_label}</span>
                            </div>
                            <div class="nv-stat-label">MODEL CONFIDENCE</div>
                            <div class="nv-stat-value">{prediction:.2%}</div>
                            <p style="color:#57534e; font-size:0.9rem; margin-top:0.75rem;">
                                Threshold: {confidence_threshold:.0%} • Duration: {len(y)/sr:.2f}s • Sample Rate: {sr} Hz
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

                tabs = st.tabs(["ACOUSTIC DSP", "BIOMARKER PROFILE", "CLINICAL REPORT"])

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
                        "DOWNLOAD CLINICAL REPORT (JSON)",
                        data=json.dumps(report_payload, indent=2),
                        file_name=f"neurovocal_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                    )
    else:
        st.info("Upload a .wav/.mp3 file, record your voice above, or select a clinical sample in the sidebar to begin.")
        c1, c2, c3 = st.columns(3)
        c1.markdown(
            """
            <div class="nv-card">
                <div class="nv-stat-label">01 // CAPTURE</div>
                <div class="nv-stat-value">Sustained /a/</div>
                <p style="color:#57534e; font-size:0.9rem; margin-top:0.5rem;">
                    Hold a steady vowel sound for 5-10 seconds in a quiet room, 6-8 inches from the mic.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            """
            <div class="nv-card">
                <div class="nv-stat-label">02 // EXTRACT</div>
                <div class="nv-stat-value">36 Biomarkers</div>
                <p style="color:#57534e; font-size:0.9rem; margin-top:0.5rem;">
                    Computes F0 pitch, Jitter, Shimmer, HNR/NHR, MFCCs, and vocal instability ratios.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c3.markdown(
            """
            <div class="nv-card">
                <div class="nv-stat-label">03 // INFERENCE</div>
                <div class="nv-stat-value">Attn Bi-LSTM</div>
                <p style="color:#57534e; font-size:0.9rem; margin-top:0.5rem;">
                    Evaluates temporal micro-tremors and generates an exportable screening dossier.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#57534e; font-family:JetBrains Mono, monospace; font-size:0.78rem;'>"
        "<strong>NEUROVOCAL.AI</strong> // BIO-ACOUSTIC SCREENING STUDIO • "
        "<a href='https://github.com/akshaanxh' target='_blank' style='color:#e11d48;'>@akshaanxh</a>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
