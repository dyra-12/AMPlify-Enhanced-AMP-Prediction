#!/usr/bin/env python3
"""
plot.py — Generate all standard plots for the AMP project.

What it makes (saved under results/plots/):
- Training curves: loss / accuracy vs epoch for each model with a *history.json*
- Model metric comparisons (bar charts): accuracy, F1, ROC-AUC (if multiple models found)
- Confusion Matrix (if y_true.npy + y_prob.npy or cm in metrics JSON)
- ROC Curve & Precision–Recall (if y_true.npy + y_prob.npy present)

Inputs it looks for (optional but recommended):
- results/logs/*_history.json          (e.g., protbert_history.json, amplify_history.json)
- results/logs/*_metrics.json          (e.g., protbert_metrics.json, amplify_metrics.json)
- results/plots/*_y_true.npy, *_y_prob.npy (e.g., protbert_y_true.npy, protbert_y_prob.npy)
- results/plots/protbert_simulated_metrics.json (fallback for CM numbers)

Usage:
  python -m src.plot
  # or with custom paths:
  python -m src.plot --logs_dir results/logs --plots_dir results/plots
"""

import os
import json
import glob
import argparse
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

# Only import sklearn when needed (for ROC/PR if we have arrays)
try:
    from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, confusion_matrix
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        try:
            return json.load(f)
        except Exception:
            return None


def find_history_files(logs_dir: str) -> Dict[str, str]:
    """Return map of model_name -> history_json_path"""
    out = {}
    for p in glob.glob(os.path.join(logs_dir, "*_history.json")):
        name = os.path.basename(p).replace("_history.json", "")
        out[name] = p
    return out


def find_metrics_files(logs_dir: str) -> Dict[str, str]:
    """Return map of model_name -> metrics_json_path"""
    out = {}
    for p in glob.glob(os.path.join(logs_dir, "*_metrics.json")):
        name = os.path.basename(p).replace("_metrics.json", "")
        out[name] = p
    return out


def plot_training_curves(model_name: str, history: Dict[str, Any], outdir: str):
    """Plot loss and accuracy vs epoch from a history.json of shape:
       { "train": [{"epoch":..., "loss":..., "accuracy":...}, ...], "val": [...]? }"""
    train = history.get("train", [])
    if not train:
        return

    epochs = [d.get("epoch") for d in train]
    train_loss = [d.get("loss") for d in train]
    train_acc = [d.get("accuracy") for d in train if "accuracy" in d]

    # Loss
    plt.figure()
    plt.plot(epochs, train_loss, marker="o")
    plt.title(f"{model_name}: Training Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(outdir, f"loss_vs_epoch_{model_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Accuracy (if present)
    if len(train_acc) == len(epochs):
        plt.figure()
        plt.plot(epochs, train_acc, marker="o")
        plt.title(f"{model_name}: Training Accuracy vs Epoch")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(outdir, f"accuracy_vs_epoch_{model_name}.png"), dpi=300, bbox_inches="tight")
        plt.close()


def collect_metrics(metrics_map: Dict[str, str]) -> List[Dict[str, Any]]:
    rows = []
    for model, path in metrics_map.items():
        js = load_json(path)
        if not js:
            continue
        rows.append({
            "model": model,
            "accuracy": js.get("accuracy"),
            "f1": js.get("f1"),
            "roc_auc": js.get("roc_auc"),
            "precision": js.get("precision"),
            "recall": js.get("recall") or js.get("sensitivity"),
            "specificity": js.get("specificity"),
            "path": path,
        })
    return rows


def bar_plot_metric(rows: List[Dict[str, Any]], metric: str, outdir: str):
    vals = [r.get(metric) for r in rows]
    labels = [r["model"] for r in rows]
    if any(v is None for v in vals):
        return
    plt.figure()
    plt.bar(labels, vals)
    plt.title(f"Model Comparison: {metric.upper()}")
    plt.xlabel("Model")
    plt.ylabel(metric.upper())
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(os.path.join(outdir, f"comparison_{metric}.png"), dpi=300, bbox_inches="tight")
    plt.close()


def load_arrays(plots_dir: str, prefix: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    y_true_path = os.path.join(plots_dir, f"{prefix}_y_true.npy")
    y_prob_path = os.path.join(plots_dir, f"{prefix}_y_prob.npy")
    if os.path.exists(y_true_path) and os.path.exists(y_prob_path):
        try:
            y_true = np.load(y_true_path)
            y_prob = np.load(y_prob_path)
            return y_true, y_prob
        except Exception:
            return None, None
    return None, None


def plot_confusion_matrix_from_arrays(prefix: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float, outdir: str):
    tn, fp, fn, tp = confusion_matrix(y_true, (y_prob >= threshold).astype(int)).ravel()
    cm = np.array([[tn, fp], [fn, tp]])

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"{prefix}: Confusion Matrix @ threshold={threshold:.3f}")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{prefix}_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix_from_json(prefix: str, metrics_json: Dict[str, Any], outdir: str):
    cm = metrics_json.get("confusion_matrix") or metrics_json.get("confusion_matrix@0.5")
    if not cm:
        return
    tn = cm.get("tn", 0)
    fp = cm.get("fp", 0)
    fn = cm.get("fn", 0)
    tp = cm.get("tp", 0)
    M = np.array([[tn, fp], [fn, tp]])

    title_suffix = ""
    if "threshold_used" in metrics_json:
        title_suffix = f" @ threshold={metrics_json['threshold_used']:.3f}"

    plt.figure()
    plt.imshow(M, interpolation="nearest")
    plt.title(f"{prefix}: Confusion Matrix{title_suffix}")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for (i, j), v in np.ndenumerate(M):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{prefix}_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_pr(prefix: str, y_true: np.ndarray, y_prob: np.ndarray, outdir: str):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"{prefix}: ROC Curve (AUC={auc:.3f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(outdir, f"{prefix}_roc_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure()
    plt.plot(rec, prec)
    plt.title(f"{prefix}: Precision–Recall Curve (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(outdir, f"{prefix}_pr_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", type=str, default="results/logs", help="Where *_history.json, *_metrics.json live")
    parser.add_argument("--plots_dir", type=str, default="results/plots", help="Where plots will be written (and arrays may live)")
    parser.add_argument("--prefix", type=str, default="protbert", help="Prefix to look for y_true/y_prob arrays (e.g., protbert)")
    parser.add_argument("--threshold", type=float, default=None, help="Threshold to use for confusion matrix with arrays. If omitted, uses 0.5 or JSON threshold if present.")
    args = parser.parse_args()

    ensure_dir(args.plots_dir)

    # 1) Training curves
    history_files = find_history_files(args.logs_dir)
    for model, hpath in history_files.items():
        hist = load_json(hpath)
        if hist:
            plot_training_curves(model, hist, args.plots_dir)

    # 2) Model comparison bars (accuracy, f1, roc_auc)
    metrics_files = find_metrics_files(args.logs_dir)
    rows = collect_metrics(metrics_files)
    if len(rows) >= 1:
        for m in ["accuracy", "f1", "roc_auc"]:
            bar_plot_metric(rows, m, args.plots_dir)

    # 3) Confusion matrix + ROC + PR from arrays (preferred)
    if SKLEARN_OK:
        y_true, y_prob = load_arrays(args.plots_dir, args.prefix)
        if y_true is not None and y_prob is not None:
            thr = 0.5
            # If a simulated metrics JSON exists with a threshold, use that unless --threshold provided
            sim_json = load_json(os.path.join(args.plots_dir, f"{args.prefix}_simulated_metrics.json"))
            if args.threshold is not None:
                thr = float(args.threshold)
            elif sim_json and "threshold_used" in sim_json:
                thr = float(sim_json["threshold_used"])

            plot_confusion_matrix_from_arrays(args.prefix, y_true, y_prob, thr, args.plots_dir)
            plot_roc_pr(args.prefix, y_true, y_prob, args.plots_dir)
        else:
            # 4) Fallback: draw confusion matrix if JSON has it
            sim_json = load_json(os.path.join(args.plots_dir, f"{args.prefix}_simulated_metrics.json"))
            if sim_json:
                plot_confusion_matrix_from_json(args.prefix, sim_json, args.plots_dir)

    print(f"✅ Plots generated under: {args.plots_dir}")


if __name__ == "__main__":
    main()
