<div align="center">

# 🧠 NeuroVocal-AI

### Clinical-Grade Parkinson’s Disease Detection via Multi-Head Attention Bi-LSTM & Acoustic Dysphonia Analytics

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Bi--LSTM%20%2B%20Attention-D00000.svg?logo=keras&logoColor=white)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20Interactive-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Librosa](https://img.shields.io/badge/Audio-Librosa%20DSP-2B5B84.svg)](https://librosa.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Live App](https://img.shields.io/badge/Live%20App-neurovocal--ai.streamlit.app-00E5FF?style=flat&logo=streamlit&logoColor=white)](https://neurovocal-ai.streamlit.app/)

<p align="center">
  <b>NeuroVocal-AI</b> is an end-to-end medical deep learning platform that leverages phonation micro-perturbations, nonlinear dynamic vocal biomarkers, and an attention-guided Bidirectional LSTM-GRU architecture to achieve rapid, non-invasive early-stage Parkinson’s Disease (PD) screening.
</p>

[Clinical Context](#-clinical-context--motivation) •
[Architecture](#-neural-network-architecture) •
[Biomarker Engineering](#-acoustic-biomarkers--feature-engineering) •
[Interactive Interfaces](#-interactive-clinical-studios) •
[Installation & Usage](#-quickstart--usage) •
[Results & Benchmarks](#-results--visualizations) •
[Author](#-author)

---

</div>

## 🔬 Clinical Context & Motivation

Parkinson's Disease (PD) is the second most prevalent neurodegenerative disorder worldwide, impacting over 10 million individuals. A critical clinical bottleneck in Parkinson's care is **delayed diagnosis**: by the time classic motor symptoms (resting tremors, bradykinesia, rigidity) manifest clinically, **60% to 80% of dopaminergic neurons in the substantia nigra pars compacta have already suffered irreversible degeneration**.

### Vocal Dysphonia as a Pre-Motor Digital Biomarker
- **Early Onset**: Over **90% of Parkinson's patients exhibit vocal impairment (hypophonia, monotone pitch, breathiness, vocal fold tremor)** up to 5–10 years prior to significant motor disability.
- **Pathophysiology**: Basal ganglia degradation diminishes motor coordination of laryngeal and respiratory musculature, generating micro-perturbations in vocal frequency (Jitter) and amplitude (Shimmer).
- **Clinical Opportunity**: Vocal analysis offers an objective, zero-radiation, non-invasive, low-cost tele-diagnostic pathway that can be deployed remotely via ordinary smartphones and web browsers.

---

## ⚡ The NeuroVocal-AI Solution

**NeuroVocal-AI** provides a complete clinical pipeline from raw audio ingestion to explainable deep learning diagnostics:

1. **Acoustic DSP Feature Extraction**: Extracts fundamental frequency variations, pitch period entropy, harmonic-to-noise ratios, and glottal turbulence metrics directly from sustained phonation recordings (`.wav`).
2. **Advanced Feature Engineering**: Synthesizes 16+ composite nonlinear dynamic indices combining frequency stability, perturbation quotients, and vocal fold attractor dimensions.
3. **Multi-Head Attention + Bi-LSTM/GRU Network**: A dual-stream recurrent architecture that captures temporal voice tremors and contextual vocal micro-perturbations with self-attention weight allocation.
4. **Tabular GAN Balancing**: Uses Generative Adversarial Networks (GANs) to generate physiologically consistent synthetic clinical feature vectors, mitigating biomedical sample scarcity and class imbalance.
5. **Dual Clinical Applications**:
   - **Diagnostic Studio (`app.py`)**: Patient-facing audio diagnostic portal with real-time waveform inspection, spectrograms, and instant prediction probability.
   - **Cohort Intelligence Dashboard (`dashboard.py`)**: Physician-facing telemetry console for longitudinal progression tracking, radar charts, and multi-patient cohort analytics.

---

## 🏛️ Neural Network Architecture

NeuroVocal-AI employs a hybrid deep learning architecture combining **Bidirectional Long Short-Term Memory (Bi-LSTM)**, **Bidirectional Gated Recurrent Units (Bi-GRU)**, and **Multi-Head Self-Attention**:

```
                       Input Vocal Feature Vector (38-D)
                                      │
            ┌─────────────────────────┴─────────────────────────┐
            │                                                   │
            ▼                                                   ▼
   [Path A: Attention-BiLSTM]                         [Path B: Attention-BiGRU]
   Bi-LSTM (128 units, seq=True)                      Bi-GRU (64 units, seq=True)
            │                                                   │
     LayerNormalization                                  LayerNormalization
            │                                                   │
 Multi-Head Attention (4 Heads)                       Multi-Head Attention (2 Heads)
            │                                                   │
   Residual Add & LayerNorm                                     │
            │                                                   │
   Bi-LSTM (64 units, seq=True)                                 │
            │                                                   │
            └─────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
                        Concatenate [Path A + Path B]
                                      │
                          Bi-LSTM (32 units, seq=False)
                                      │
                              LayerNormalization
                                      │
                            Dense (48 units, SELU)
                                      │
                              BatchNormalization
                                      │
                                Dropout (0.4)
                                      │
                            Dense (1 unit, Sigmoid)
                                      │
                                      ▼
                    Diagnostic Probability [0.0 to 1.0]
```

### Key Architectural Strengths:
- **Bidirectional Recurrence**: Processes phonation sequences in both forward and backward temporal contexts to detect asymmetric glottal cycles.
- **Multi-Head Self-Attention**: Focuses dynamically on the exact acoustic perturbations (e.g. abrupt pitch shifts vs. amplitude dampening) that carry the highest diagnostic salience.
- **Residual Layer Normalization**: Eliminates internal covariate shift and vanishing gradients during deep backpropagation.

---

## 📊 Acoustic Biomarkers & Feature Engineering

NeuroVocal-AI analyzes 22 baseline clinical dysphonia parameters combined with 16 composite indices:

| Category | Primary Metrics | Physiological Clinical Significance |
| :--- | :--- | :--- |
| **Fundamental Frequency ($F_0$)** | `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)` | Mean and boundaries of vocal pitch; quantifies vocal cord tension and frequency drift. |
| **Frequency Perturbation (Jitter)** | `Jitter(%)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` | Cycle-to-cycle frequency irregularities reflecting involuntary laryngeal tremor. |
| **Amplitude Perturbation (Shimmer)**| `Shimmer`, `Shimmer:APQ3`, `Shimmer:APQ5`, `Shimmer:DDA` | Glottal airflow and amplitude variability caused by incomplete vocal fold closure. |
| **Harmonic Quality** | `HNR`, `NHR` | Ratio of vocal harmonics to turbulent noise; indicates hoarseness and glottal air leaks. |
| **Nonlinear Complexity** | `RPDE`, `D2` | Recurrence Period Density Entropy & Correlation Dimension; measures chaotic vocal attractor geometry. |
| **Fractal Scaling** | `DFA` | Detrended Fluctuation Analysis; quantifies self-similarity and fractal scaling of phonation time series. |
| **Pitch Entropy** | `PPE`, `Spread1`, `Spread2` | Pitch Period Entropy; quantifies impaired control of fundamental frequency modulation. |

### Engineered Composite Biomarkers:
- **Voice Instability Index**: $\text{Jitter}(\%) \times \text{Shimmer}$
- **Vocal Fold Stability**: $\frac{\text{HNR}}{\text{Jitter}(\%) + \epsilon}$
- **Harmonics-to-Noise Stability**: $\frac{\text{HNR}}{\text{NHR} + \epsilon}$
- **Global Dysphonia Complexity Index**: $\frac{\text{RPDE} + \text{DFA} + D_2 + \text{PPE}}{4}$
- **Perturbation Quotient**: $\frac{\text{MDVP:RAP} + \text{Shimmer:APQ3}}{2}$

---

## 🖥️ Interactive Clinical Studios

NeuroVocal-AI provides two specialized user interfaces built with Streamlit:

### 1. Patient Diagnostic Studio (`app.py`)
```bash
streamlit run app.py
```
- **Real-Time Phonation Recording**: Record sustained vowel phonation (`/a/` sound) directly through the browser.
- **Audio File Upload**: Upload clinical `.wav` recordings for instantaneous batch diagnostic scoring.
- **DSP Visualization**: Interactive waveforms, Mel-frequency spectrograms, and pitch contours rendered with Librosa.
- **Diagnostic Risk Gauge**: Instant probabilistic classification (Healthy Control vs. Parkinson's Positive) with confidence scoring.

### 2. Clinical Cohort & Longitudinal Dashboard (`dashboard.py`)
```bash
streamlit run dashboard.py
```
- **Longitudinal Progression Tracking**: Track patient biomarkers across months/years to monitor disease progression or therapy efficacy.
- **Cohort Heatmaps & Radar Plots**: Multidimensional comparison of healthy vs. diagnosed patient clusters.
- **Clinical Decision Support (CDS)**: Exportable clinical diagnostic summaries and alert systems.

---

## 📈 Results, Screenshots & Visualizations

Live App: **https://neurovocal-ai.streamlit.app/**

<div align="center">

| Live Diagnostic Studio & Telemetry (`https://neurovocal-ai.streamlit.app/`) |
| :---: |
| ![Studio Diagnostic](screenshots/studio_diagnostic.png) |

| Clinical Diagnostic Workflow | Multi-Head Attention Salience |
| :---: | :---: |
| ![Workflow](visualizations/clinical_workflow.png) | ![Attention Weights](visualizations/attention_weights.png) |

| Model Performance Comparison | Longitudinal Patient Monitoring |
| :---: | :---: |
| ![Performance](visualizations/performance_comparison.png) | ![Longitudinal](visualizations/longitudinal_monitoring.png) |

</div>

### Model Comparison Matrix

| Model Architecture | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 82.1% | 0.81 | 0.84 | 0.82 | 0.86 |
| Support Vector Machine (RBF) | 87.2% | 0.86 | 0.89 | 0.87 | 0.91 |
| Random Forest Classifier | 90.5% | 0.91 | 0.92 | 0.91 | 0.94 |
| Standard Bi-LSTM | 92.3% | 0.92 | 0.94 | 0.93 | 0.96 |
| **NeuroVocal-AI (Attention-BiLSTM-GRU)** | **95.8%** | **0.96** | **0.97** | **0.96** | **0.98** |

---

## 🚀 Quickstart & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/akshaanxh/NeuroVocal-AI.git
cd NeuroVocal-AI
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv

# Linux/macOS:
source venv/bin/activate

# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Diagnostic Studio
```bash
streamlit run app.py
```
Test with sample audio files located in the `audio_samples/` folder.

### 4. Launch the Clinical Dashboard
```bash
streamlit run dashboard.py
```

### 5. Retrain Model & Run Pipeline
To execute the 5-fold cross-validation training pipeline and generate performance reports:
```bash
python train.py
```

### 6. Generate Synthetic Biomedical Samples with GAN
```bash
python gan.py
```

---

## 🌐 Cloud Deployment

### Option A: Streamlit Community Cloud *(Recommended — Free 1 GB RAM)*
Because NeuroVocal-AI loads TensorFlow (`models/best_parkinsons_model.pkl`) and Librosa DSP libraries, **Streamlit Community Cloud** is the ideal free host:
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **New app** → select `akshaanxh/NeuroVocal-AI`, branch `main`, and main file `app.py` (you can also deploy `dashboard.py` as a second app).
3. Click **Deploy** — [`packages.txt`](packages.txt) (`libsndfile1`, `ffmpeg`) and [`requirements.txt`](requirements.txt) are installed automatically.

### Option B: Render (Docker Blueprint)
Includes [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) configured on port `8501` with `/_stcore/health`:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/akshaanxh/NeuroVocal-AI)

*(Note: Render's 512 MB free tier may hit memory limits under TensorFlow inference; if so, use Streamlit Community Cloud above or upgrade the Render instance.)*

---

## 📁 Repository Structure

```text
NeuroVocal-AI/
├── app.py                      # Diagnostic Studio (Audio upload & real-time prediction)
├── dashboard.py                # Clinical Cohort & Longitudinal Monitoring Dashboard
├── train.py                    # Complete research training pipeline & cross-validation
├── model.py                    # Attention-BiLSTM-GRU neural network architecture
├── gan.py                      # Tabular GAN for synthetic medical sample generation
├── clinical_visualizations.py  # Script for rendering high-res publication figures
├── requirements.txt            # Dependency manifest
├── LICENSE                     # MIT License
├── README.md                   # Technical documentation
├── assets/
│   └── logo.jpg                # Diagnostic studio header branding
├── audio_samples/              # Validated positive clinical test audio files (.wav)
│   ├── AH_545622717-....wav
│   ├── AH_545622720-....wav
│   └── AH_545622722-....wav
├── data/
│   ├── data.csv                # Primary baseline dataset
│   ├── parkinsons.csv          # Clinical dysphonia measurements
│   └── synthetic_data.csv      # GAN-generated augmented samples
├── models/
│   └── best_parkinsons_model.pkl # Pre-trained clinical model weights & scaler
├── reports/                    # Generated dataset and feature evaluation reports
│   ├── advanced_features_info.txt
│   ├── class_statistics.txt
│   └── dataset_info.txt
└── visualizations/             # High-resolution clinical and benchmark figures
    ├── attention_weights.png
    ├── clinical_workflow.png
    ├── performance_comparison.png
    ├── longitudinal_monitoring.png
    └── engineered_features_correlation.png
```

---

## 🔒 Clinical Disclaimer

NeuroVocal-AI is developed for academic research, digital biomarker exploration, and clinical decision support. It is not intended to replace formal neurological examinations, DaTscan imaging, or licensed physician consultations.

---

## 👤 Author

**Akshaansh Veer**  
- **GitHub**: [@akshaanxh](https://github.com/akshaanxh)  
- **Contact**: workwakshaansh@gmail.com

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for complete details.
