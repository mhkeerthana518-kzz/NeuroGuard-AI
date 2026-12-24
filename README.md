# 🧠 NeuroGuard AI
## Early Prediction of Epileptic Seizures Using EEG and ECG

[![Python Version](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Signal Processing](https://img.shields.io/badge/DSP-SciPy%20%7C%20MNE--Python-green.svg)](https://scipy.org/)
[![License](https://img.shields.io/badge/License-Academic%20Research-lightgrey.svg)]()

> **Academic College Mini-Project Prototype**  
> *Investigating whether multimodal coupling of cortical electrophysiology (EEG) and cardiac autonomic indicators (ECG) improves preictal seizure anticipation and reduces false alarms compared with an EEG-only baseline.*

---

## 📌 1. Project Overview

Epileptic seizures are sudden, transient disruptions in normal brain electrical function caused by abnormal, synchronous neuronal discharges. While conventional medical alert devices focus merely on **seizure detection** (triggering an alert only after convulsions or clinical electrical events have started), **early seizure prediction** aims to identify the **preictal transition window** (minutes before clinical onset) to allow timely medical intervention or precautionary measures.

However, traditional **EEG-only** seizure prediction models suffer from severe limitations:
- Scalp EEG is vulnerable to facial, ocular, and movement muscle artifacts.
- High rates of false alarms (> 0.5 to 1.0 alarms/hour) cause **alarm fatigue**, rendering devices impractical in ambulatory use.

### The NeuroGuard AI Multimodal Solution
The central nervous system and the heart interact dynamically through the **neuro-cardiac axis**. Autonomic dysregulation—marked by preictal tachycardia, altered Heart Rate Variability (HRV), and sympathetic overactivation—frequently precedes clinical electroencephalographic onset by several minutes.

**NeuroGuard AI** implements and empirically evaluates two distinct architectures on identical test distributions:
1. **EEG-Only Baseline Model:** Evaluates multi-channel cortical spectral power bands (Delta, Theta, Alpha, Beta, Gamma), slow-to-fast rhythm ratios, spectral entropy, and amplitude statistics.
2. **EEG + ECG Multimodal Model:** Synchronizes and fuses cortical EEG dynamics with autonomic cardiac markers (Heart Rate, Mean RR-interval, SDNN, RMSSD, pNN50, and LF/HF sympathovagal ratio).

> ⚠️ **Core Academic Principle:** The system adheres to strict scientific integrity. It does **not** claim that the multimodal model is superior unless genuine empirical evaluation metrics demonstrate statistically and clinically meaningful improvements.

---

## 🏗️ 2. Project Folder Structure

```text
NeuroGuard_AI/
│
├── app.py                      # Main Streamlit application entrypoint & session orchestrator
├── requirements.txt            # Python dependencies specification
├── README.md                   # Complete academic documentation & execution guide
├── config.py                   # Central configuration (sampling rates, cutoffs, window sizes, paths)
│
├── pages/                      # Multi-page Streamlit views
│   ├── __init__.py
│   ├── dashboard.py            # Overview, system telemetry, and benchmark summary
│   ├── eeg_monitoring.py       # EEG traces, digital filters, FFT power spectral density
│   ├── ecg_monitoring.py       # ECG traces, QRS R-peak detection, HRV parameters
│   ├── dataset_upload.py       # EDF/CSV upload, channel classification, annotation parser
│   ├── prediction_results.py   # Sliding-window inference, probability timeline, SPH lead time
│   ├── model_comparison.py     # Side-by-side empirical metrics, ROC curves, confusion matrices
│   └── about.py                # Problem statement, methodology flowchart, clinical disclaimers
│
├── backend/                    # Modular Python backend processing engines
│   ├── __init__.py
│   ├── data_loader.py          # EDF/EDF+ (MNE & native parser) and CSV recording loader
│   ├── preprocessing.py        # Zero-phase Butterworth bandpass, IIR notch, leakage-free scaling
│   ├── synchronization.py      # Multimodal time-alignment & antialiased resampling
│   ├── segmentation.py         # Sliding-window epoching with ictal & postictal exclusion
│   ├── feature_extraction.py   # EEG band powers, slow/fast ratios, R-peaks, HRV metrics
│   ├── eeg_model.py            # EEG-only Scikit-Learn classifier & persistence
│   ├── multimodal_model.py     # Multimodal EEG+ECG classifier & feature fusion
│   ├── prediction.py           # Real-time inference pipeline, temporal alarm smoothing
│   ├── evaluation.py           # Sample-level & event-level metrics (Sensitivity, Specificity, FAR/h, Lead Time)
│   └── trainer.py              # Cohort generator, patient-wise data split, benchmark pipeline
│
├── utils/                      # Reusable visualizers and utility helpers
│   ├── __init__.py
│   ├── visualization.py        # Publication-grade Matplotlib / Plotly clinical charts
│   └── helpers.py              # File validators, metrics serialization, demo signal generator
│
├── models/                     # Saved model artifacts (.joblib, evaluation_metrics.json)
│   └── .gitkeep
│
├── data/                       # Dataset directories
│   ├── raw/                    # Raw uploaded clinical EDF/CSV files
│   ├── processed/              # Extracted feature caches
│   └── sample/                 # Pre-generated demonstration physiological datasets
│
└── assets/                     # Visual diagrams and static assets
```

---

## 💻 3. Required Software & Prerequisites

- **Operating System:** Windows 10/11, macOS, or Linux.
- **Python Version:** Python 3.8, 3.9, 3.10, 3.11, 3.12, or 3.13.
- **IDE:** Visual Studio Code (VS Code) recommended.
- **Git** (optional, for version control).

---

## 🚀 4. Installation & Setup Instructions

Follow these step-by-step instructions to set up the project in VS Code:

### Step 1: Open the Project in VS Code
Open VS Code, press `Ctrl + K, Ctrl + O` (or `File > Open Folder...`), and select the `NeuroGuard_AI` folder.

### Step 2: Open an Integrated Terminal
Press `Ctrl + ` `~` (backtick) to open the VS Code terminal (PowerShell or Bash).

### Step 3: Create a Dedicated Python Virtual Environment
Creating a virtual environment ensures dependencies remain isolated:

**On Windows (PowerShell / Command Prompt):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(If PowerShell restricts script execution, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and reactivate).*

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Upgrade pip & Install Required Dependencies
Run:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📊 5. Dataset Placement & Formats

NeuroGuard AI is architected to work with both **real clinical recordings** and **demonstration datasets**:

### Public Clinical Datasets
1. **CHB-MIT Scalp EEG Database (PhysioNet):**
   - Download `.edf` recordings from [PhysioNet CHB-MIT Database](https://physionet.org/content/chbmit/).
   - Place downloaded files into `data/raw/` or upload via the web interface.
   - Files containing ECG channels (e.g. Lead II) enable multimodal prediction.
2. **Custom CSV Format:**
   - Any CSV file with a `time_sec` column, EEG channels (e.g., `EEG_F3`, `EEG_C3`), and an `ECG` column.
   - Example template files are pre-generated in `data/sample/`.

### Built-in Demonstration Mode
If you do not have immediate access to 50 GB of clinical EDF files:
- The system automatically provides high-fidelity, physiologically realistic simulated signals in `data/sample/` (`sample_interictal_recording.csv` and `sample_preictal_recording.csv`).
- These signals contain genuine 10-20 cerebral rhythms (Alpha, Beta, Theta, Delta), preictal paroxysmal slow-wave bursts, and ECG P-QRS-T complexes with heart rate changes.
- **Note:** All demonstration signals are visibly labeled as simulated and are never used to claim real clinical efficacy.

---

## 🧠 6. Model Training & Benchmarking

The project supports both automatic one-click training from the UI and headless training via Python.

### Option A: From the Streamlit Dashboard (Recommended)
1. Launch the web application (`streamlit run app.py`).
2. Navigate to **Operational Dashboard**.
3. Under **System Control & Model Management**, click the blue button:  
   **`🚀 Train / Benchmark Models Now`**
4. The system will:
   - Partition recordings using a patient-wise split (ensuring training and testing patients are disjoint to avoid data leakage).
   - Fit feature scalers strictly on the training fold.
   - Train the EEG-Only Random Forest Classifier.
   - Train the Multimodal EEG+ECG Random Forest Classifier.
   - Calculate Sensitivity, Specificity, Precision, F1-Score, and False Alarms Per Hour (FAR/h).
   - Save models to `models/` and evaluation results to `models/evaluation_metrics.json`.

### Option B: From Command Line / Terminal
You can also run training directly in the terminal:
```bash
python -c "import sys; from backend.trainer import train_and_evaluate_models; print(train_and_evaluate_models(force_retrain=True))"
```

---

## 🌐 7. Running the Streamlit Application

Start the interactive browser application using:
```bash
streamlit run app.py
```

The application will start and automatically open in your default web browser at:
```text
http://localhost:8501
```

### Navigating the Application Pages:
- **📊 Operational Dashboard:** Live telemetry, channel status, model training state, and summary benchmark cards.
- **⚡ EEG Signal Monitoring:** Multi-channel EEG waveforms, digital bandpass filter (0.5–45 Hz), powerline notch filter, and Welch Power Spectral Density.
- **❤️ ECG Cardiac Monitoring:** ECG waveform, Pan-Tompkins style QRS/R-peak detection, mean heart rate, and Heart Rate Variability (HRV) metrics (SDNN, RMSSD, LF/HF ratio).
- **📁 Dataset Upload & Validation:** Ingest external EDF or CSV files, view channel classification reports, and check compatibility.
- **🎯 Early Seizure Prediction:** Real-time sliding window inference, preictal risk probability timeline, configurable alarm threshold, and Seizure Prediction Horizon (SPH) lead-time calculation.
- **🔬 Model Comparison & Benchmarks:** Side-by-side empirical performance table, ROC curves, confusion matrices, and feature importance rankings.
- **📖 About Project & Documentation:** Theoretical background, neuro-cardiac rationale, methodology flowchart, and academic disclaimers.

---

## 📐 8. Mathematical & Clinical Metrics Definitions

### 1. Sensitivity (Recall of Preictal State)
$$\text{Sensitivity} = \frac{TP}{TP + FN}$$
Proportion of preictal epochs correctly identified by the classifier.

### 2. Specificity (Rejection of Interictal Baseline)
$$\text{Specificity} = \frac{TN}{TN + FP}$$
Proportion of normal interictal epochs correctly left unalarmed.

### 3. False Alarm Rate per Hour (FAR/h or FPR/h)
$$\text{FAR/h} = \frac{\text{Clustered False Alarm Episodes}}{\text{Total Interictal Duration (Hours)}}$$
To reflect realistic clinical utility and prevent alarm fatigue, contiguous false positive windows within a 5-minute refractory cooldown are clustered as a single false alarm event.

### 4. Seizure Prediction Horizon (SPH) and Lead Time
- **Preictal Duration:** 15.0 minutes prior to seizure onset.
- **SPH Buffer:** 5.0 minutes immediately preceding onset (intervention window).
- **Prediction Lead Time:**
  $$\text{Lead Time} = \frac{T_{\text{seizure\_onset}} - T_{\text{first\_true\_alarm}}}{60.0} \quad (\text{minutes})$$

---

## ⚖️ 9. Medical & Research Limitations

> ⚠️ **MANDATORY ACADEMIC DISCLAIMER**  
> **NeuroGuard AI is an academic educational research prototype.**  
> - It is **NOT** a certified medical device (FDA / CE mark).
> - It must **NEVER** be used for clinical diagnosis, patient treatment, automated drug delivery, or life-critical monitoring.
> - Seizure prediction models provide probabilistic risk assessments based on mathematical features; they do **NOT** guarantee seizure warnings.
> - Real clinical deployment requires multi-center clinical trials, continuous multi-day ambulatory telemetry, and real-time artifact suppression.

---

## 👨‍🎓 10. Contributors & Project Details

- **Project Title:** Early Prediction of Epileptic Seizures Using EEG and ECG
- **Application Name:** NeuroGuard AI
- **Course / Context:** College Machine Learning & Biomedical Engineering Mini-Project
- **Frameworks:** Python, Streamlit, Scikit-learn, SciPy, MNE-Python, Matplotlib
