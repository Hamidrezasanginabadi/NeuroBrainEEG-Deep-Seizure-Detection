
import os
import json
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from .config import REPORT_DIR, N_EPOCHS, BATCH_SIZE, LEARNING_RATE
from .preprocess import prepare_datasets
from .models import EEGMLPClassifier


def train_model():
    X_train, X_test, y_train, y_test = prepare_datasets()

    os.makedirs(REPORT_DIR, exist_ok=True)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = EEGMLPClassifier(input_dim=X_train.shape[1])
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(N_EPOCHS):
        epoch_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        print(f"Epoch {epoch + 1}/{N_EPOCHS} - Loss: {np.mean(epoch_losses):.4f}")

    model.eval()
    with torch.no_grad():
        logits_test = model(X_test_t).numpy()
        probs = 1 / (1 + np.exp(-logits_test))
        y_pred = (probs > 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    try:
        auc = roc_auc_score(y_test, probs)
    except ValueError:
        auc = float("nan")

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(auc),
    }

    metrics_path = os.path.join(REPORT_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    model_path = os.path.join(REPORT_DIR, "eeg_mlp_classifier.pt")
    torch.save(model.state_dict(), model_path)

    print("Training completed. Metrics saved to", metrics_path)
    print("Model saved to", model_path)


if __name__ == "__main__":
    train_model()
