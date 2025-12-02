
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
from .config import DATA_PATH, TEST_SIZE, RANDOM_SEED, N_CHANNELS


def bandpass_filter(data, lowcut=0.5, highcut=45.0, fs=256, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, data, axis=-1)


def load_eeg_data(path: str = None):
    if path is None:
        path = DATA_PATH
    df = pd.read_csv(path)
    feature_cols = [f"ch{i}" for i in range(1, N_CHANNELS + 1)]
    X = df[feature_cols].values.reshape(len(df), N_CHANNELS, -1)
    y = df["label"].values.astype(int)
    return X, y


def extract_basic_features(X):
    feats = []
    for sample in X:
        ch_feats = []
        for ch in sample:
            ch_feats.extend([
                np.mean(ch),
                np.std(ch),
                np.max(ch) - np.min(ch),
                np.mean(np.abs(np.diff(ch))),
            ])
        feats.append(ch_feats)
    return np.array(feats)


def prepare_datasets(test_size: float = TEST_SIZE):
    X, y = load_eeg_data()
    X_filt = bandpass_filter(X)
    X_feats = extract_basic_features(X_filt)
    X_train, X_test, y_train, y_test = train_test_split(
        X_feats, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )
    return X_train, X_test, y_train, y_test
