import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

OUTPUTS_DIR = "/content/drive/MyDrive/watson-outputs"
CLASS_NAMES = ["entailment", "neutral", "contradiction"]


def load_run(name, outputs_dir=OUTPUTS_DIR):
    """Load the saved results of one run folder."""
    folder = os.path.join(outputs_dir, name)
    run = {}
    for key in ["history", "info"]:
        with open(os.path.join(folder, f"{key}.json")) as f:
            run[key] = json.load(f)
    for key in ["val_probs", "test_probs"]:
        run[key] = np.load(os.path.join(folder, f"{key}.npy"))
    return run


def evaluate(probs, y_true):
    """Accuracy, plus macro and weighted precision, recall and F1."""
    if probs.shape != (len(y_true), 3):
        raise ValueError(f"Expected probs of shape {(len(y_true), 3)}, got {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("probs contains NaN or infinite values")
    if (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-3):
        raise ValueError("Rows do not sum to 1. Did you save logits? Apply softmax first.")
    y_pred = probs.argmax(axis=1)
    results = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ["macro", "weighted"]:
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2], average=avg, zero_division=0)
        results.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f1})
    return results


def plot_confusion_matrix(probs, y_true, title):
    """Row-normalized confusion matrix: each row shows where that true class went."""
    cm = confusion_matrix(y_true, probs.argmax(axis=1), labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", values_format=".2f")
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


def plot_history(history, title):
    """Training and validation loss and accuracy. The dashed line is the best val loss."""
    epochs = range(1, len(history["loss"]) + 1)
    best = int(np.argmin(history["val_loss"])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(epochs, history[metric], marker="o", label="train")
        ax.plot(epochs, history[f"val_{metric}"], marker="o", label="validation")
        ax.axvline(best, color="gray", linestyle="--", label=f"best val loss (epoch {best})")
        ax.set(xlabel="epoch", ylabel=metric, title=f"{title}: {metric}")
        ax.legend()
    fig.tight_layout()
    plt.show()
