
# NeuroBrainEEG: Deep Learning for EEG-Based Seizure Detection

This repository contains a **biomedical engineering** project focused on 
**EEG (Electroencephalography) signal analysis** for **seizure (epileptic) detection**.
The project is structured as a realistic research/engineering workflow that would be 
used in a neuroscience / neuroengineering / biomedical data science position.

## Project Overview

- **Domain**: Biomedical Engineering – Brain & Neuroscience (EEG)
- **Task**: Binary classification of EEG segments (Seizure vs. Non‑Seizure)
- **Signals**: Multi‑channel EEG time‑series (8 channels, 256 Hz sampling)
- **Pipeline**:
  1. Data loading & basic cleaning
  2. Signal filtering (band‑pass, notch)
  3. Feature extraction in time & frequency domain
  4. Training a deep 1D‑CNN model for classification
  5. Evaluation with accuracy, precision, recall, F1, ROC‑AUC
  6. Saving trained model and metrics

> ⚠️ **Note:** The data in the `data/` folder is synthetic and generated for demonstration 
> and portfolio purposes only. The code, however, is written so that it can be easily 
> adapted to real EEG datasets (e.g., CHB‑MIT, TUH EEG, Bonn dataset) by changing the 
> data loader.

---

## Repository Structure

```text
NeuroBrainEEG_Project/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocess.py
│   ├── models.py
│   ├── train.py
│   └── evaluate.py
├── data/
│   └── synthetic_eeg_signals.csv
└── reports/
    └── exploratory_report.md
```

---

## Quick Start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Run preprocessing + training:

```bash
python -m src.train
```

This will:

- Load the EEG data from `data/synthetic_eeg_signals.csv`
- Apply basic preprocessing and feature extraction
- Train a 1D‑CNN classifier
- Save the model checkpoint and metrics to `reports/`

3. Evaluate a saved model (example):

```bash
python -m src.evaluate
```

---

## Biomedical & Neuroengineering Context (Short Summary)

Epileptic seizures are characterized by abnormal, excessive, or synchronous neuronal activity 
in the brain. EEG is a non‑invasive, high‑temporal‑resolution tool widely used to monitor 
brain electrical activity. Automatic seizure detection with deep learning can:

- Reduce the workload of neurologists
- Enable real‑time monitoring in ICU and wearable devices
- Improve early diagnosis and personalized treatment

This project combines **biomedical signal processing**, **neurophysiology knowledge**, and 
**deep learning** to showcase applied skills for medical engineering roles.

---

## How to Adapt to Real EEG Datasets

- Replace `data/synthetic_eeg_signals.csv` with your own dataset (one row per segment).
- Ensure column naming: `ch1` ... `ch8`, and a binary label column `label` (0/1).
- Modify `config.py` to change sampling rate, number of channels, window length, etc.

---

## Author Notes (For Recruiters)

This project is designed as a **portfolio piece** to demonstrate:

- Solid understanding of **biomedical signal processing** (EEG)
- Familiarity with **neuroscience / neuroengineering** concepts
- Experience with **Python, NumPy, SciPy, PyTorch, scikit‑learn**
- Ability to structure a clean, modular research‑grade codebase

