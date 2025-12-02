
import os
import json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from .config import REPORT_DIR
from .preprocess import prepare_datasets
from .models import EEGMLPClassifier


def evaluate_saved_model():
    X_train, X_test, y_train, y_test = prepare_datasets()

    model = EEGMLPClassifier(input_dim=X_train.shape[1])
    model_path = os.path.join(REPORT_DIR, "eeg_mlp_classifier.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Run src.train first.")

    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        logits = model(X_test_t).numpy()
        probs = 1 / (1 + np.exp(-logits))
        y_pred = (probs > 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    cm_path = os.path.join(REPORT_DIR, "confusion_matrix.npy")
    np.save(cm_path, cm)

    print("Confusion matrix saved to", cm_path)
    print("Confusion matrix:\n", cm)


if __name__ == "__main__":
    evaluate_saved_model()
