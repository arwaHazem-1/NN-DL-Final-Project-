"""Metrics and plots.

Reported metrics (course requirements + the paper's own metrics):
    accuracy, confusion matrix, per-class precision / recall / F1   (course)
    specificity, recall (sensitivity), precision, F1                (paper, Table 2)
    inference time per image and model size                         (paper, Table 3)
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def probs_to_labels(probs):
    """Sigmoid output (N,1) -> threshold 0.5; softmax output (N,C) -> argmax."""
    if probs.shape[1] == 1:
        return (probs[:, 0] >= 0.5).astype(int)
    return probs.argmax(axis=1)


def compute_metrics(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(class_names)),
                                                 zero_division=0)
    # specificity of class k = TN / (TN + FP), one-vs-rest
    total = cm.sum()
    spec = []
    for k in range(len(class_names)):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = total - tp - fp - fn
        spec.append(tn / (tn + fp) if tn + fp else 0.0)
    per_class = {c: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                     "specificity": float(spec[k]), "support": int(s[k])}
                 for k, c in enumerate(class_names)}
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()), "macro_specificity": float(np.mean(spec)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "report": classification_report(y_true, y_pred, target_names=class_names, digits=4,
                                        zero_division=0),
    }
    if len(class_names) == 2:  # paper-style binary metrics, positive class = label 1
        pos = per_class[class_names[1]]
        out.update({"binary_recall": pos["recall"], "binary_precision": pos["precision"],
                    "binary_f1": pos["f1"], "binary_specificity": pos["specificity"]})
    return out


def inference_time(model, x_single, repeats=200):
    """Average seconds to classify ONE image (batch size 1), like the paper's Table 3."""
    x = x_single[np.newaxis]
    model(x, training=False)                     # warm-up (graph tracing)
    t0 = time.perf_counter()
    for _ in range(repeats):
        model(x, training=False)
    return (time.perf_counter() - t0) / repeats


def model_size_mb(path):
    return os.path.getsize(path) / 1e6


def plot_curves(history, out_png, title):
    """Training vs validation accuracy and loss per epoch."""
    ep = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, history["accuracy"], label="train")
    ax[0].plot(ep, history["val_accuracy"], label="validation")
    ax[0].set(title=f"{title} - accuracy", xlabel="epoch", ylabel="accuracy")
    ax[1].plot(ep, history["loss"], label="train")
    ax[1].plot(ep, history["val_loss"], label="validation")
    ax[1].set(title=f"{title} - loss", xlabel="epoch", ylabel="loss")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confusion(cm, class_names, out_png, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
