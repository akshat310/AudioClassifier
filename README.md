# 🎙️ VoiceID — Audio Gender Classification

A full ML pipeline to classify **Male vs Female** voices from audio files,  
with a beautiful Flask web app supporting **live recording** + **file upload**.

---

## 📁 Project Structure

```
audio_classification/
├── audio_gender_classification.ipynb   ← Training notebook (run this first!)
├── app.py                              ← Flask web application
├── requirements.txt
├── templates/
│   └── index.html                      ← Web UI
├── model/                              ← Auto-created after training
│   ├── gender_classifier.pkl
│   ├── label_encoder.pkl
│   ├── config.json
│   └── *.png                           ← 14 analysis plots
├── uploads/                            ← Temp folder (auto-cleaned)
└── dataset/                            ← YOUR DATASET (you provide this)
    ├── male/
    │   ├── audio1.wav
    │   └── ...
    └── female/
        ├── audio1.wav
        └── ...
```

---

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset
Place WAV files in:
```
dataset/male/    → male voice WAV files
dataset/female/  → female voice WAV files
```

### 3. Train the Model (Jupyter Notebook)
```bash
jupyter notebook audio_gender_classification.ipynb
```
Run **all cells** top to bottom. This will:
- Extract 180+ acoustic features per audio file
- Generate 14 deep analysis plots saved to `model/`
- Train 6 classifiers (SVM, RF, GBM, Logistic, KNN)
- Pick the best model automatically
- Save everything to `model/`

### 4. Run the Flask App
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

---

## 🧪 Features

### Notebook Analysis (14 Deep-Dive Plots)
| Plot | Description |
|------|-------------|
| 01 | Class distribution — bar, pie, imbalance ratio |
| 02 | Waveforms, Mel spectrograms, MFCC heatmaps, F0/pitch |
| 03 | Feature distributions (KDE + histogram) per class |
| 04 | Box plots with statistical tests |
| 05 | Full feature correlation matrix (heatmap) |
| 06 | Target correlation — which features predict gender most |
| 07 | Volcano plot — effect size vs p-value |
| 08 | PCA (2D + scree) and t-SNE embedding |
| 09 | Model accuracy / F1 / AUC comparison |
| 10 | Confusion matrices for all 6 models |
| 11 | ROC curves for all models |
| 12 | CV score violin plots |
| 13 | Random Forest feature importance + cumulative |
| 14 | Learning curves (bias/variance diagnosis) |

### Web App Features
- 🎤 **Live microphone recording** — record up to 10 seconds
- 📂 **File upload** — drag & drop or browse (WAV/MP3/OGG/FLAC/M4A)
- 📊 **Confidence bars** — visual probability for each class
- 🔬 **Audio statistics** — pitch (F0), RMS energy, spectral centroid, ZCR
- ✨ **Live waveform** — animated visualiser during recording

### Acoustic Features Extracted
- **MFCCs** (40 coefficients × mean + std)
- **Delta MFCCs** (temporal derivatives)
- **Chroma** features
- **Mel spectrogram** stats
- **Spectral centroid / bandwidth / rolloff / contrast**
- **Zero Crossing Rate** & **RMS Energy**
- **Fundamental Frequency (F0/Pitch)** via pYIN
- **Tempo**

**Total: ~180 features per audio clip**

---

## 🤖 Models Trained
- SVM with RBF kernel
- SVM with Linear kernel
- Random Forest (200 trees)
- Gradient Boosting (150 estimators)
- Logistic Regression
- K-Nearest Neighbors

All use a StandardScaler pipeline. Best model is auto-selected by test accuracy.

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/predict/upload` | POST | Classify uploaded audio file |
| `/predict/record` | POST | Classify recorded audio blob |
| `/model/info` | GET | Model metadata and config |
| `/health` | GET | Health check |

---

## ⚙️ Configuration

Edit `app.py` top section to change:
```python
SAMPLE_RATE = 22050   # Audio sample rate
DURATION    = 3       # Seconds to analyze per clip
N_MFCC      = 40      # Number of MFCC coefficients
```

> **Important:** These must match the notebook's settings exactly.

---

## 📝 Tips for Best Accuracy
- Use at least **50 files per class** (more = better)
- All files should be **clean speech** (minimal background noise)
- Aim for **2–10 seconds** per clip
- Diverse speakers improve generalization
