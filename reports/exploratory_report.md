
# Exploratory EEG Analysis – Synthetic Dataset

This short report documents the exploratory data analysis (EDA) performed on the synthetic EEG dataset.

## 1. Dataset Description

- 800 samples of EEG segments
- 8 channels per sample
- Each segment corresponds to a short time window of EEG (simulated)
- Binary label: 0 = non‑seizure, 1 = seizure

## 2. Basic Statistics

- Channels are normalized around 0 with moderate variance
- Seizure segments tend to show higher amplitude and slightly higher variance
- Class distribution is approximately balanced (about 50/50)

## 3. Next Steps

- Apply band‑pass filtering (0.5–45 Hz)
- Extract time‑domain and simple frequency‑domain features
- Train a deep learning model on the extracted features
