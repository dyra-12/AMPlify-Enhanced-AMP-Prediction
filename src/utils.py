import os
import json
import random
import logging
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # reproducibility
    torch.backends.cudnn.benchmark = False


def get_logger(name: str = "train", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    ch = logging.StreamHandler()
    ch.setLevel(level)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s",
                            datefmt="%H:%M:%S")
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def save_json(obj: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


@dataclass
class EarlyStopping:
    patience: int = 5
    mode: str = "min"  # "min" for loss, "max" for score
    delta: float = 0.0
    best: Optional[float] = None
    counter: int = 0
    stopped: bool = False

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False
        improve = (value < self.best - self.delta) if self.mode == "min" else (value > self.best + self.delta)
        if improve:
            self.best = value
            self.counter = 0
            return False
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped = True
        return self.stopped


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    y_prob: probability for positive class shape (N,)
    """
    y_pred = (y_prob >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    # specificity = TN / (TN + FP)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "roc_auc": auc,
    }


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """
    Accepts shape (N,2) or (N,). Returns positive-class probabilities shape (N,)
    """
    if logits.dim() == 2 and logits.size(-1) == 2:
        return torch.softmax(logits, dim=-1)[:, 1]
    return torch.sigmoid(logits).view(-1)


def move_to(device, *tensors):
    return [t.to(device) if torch.is_tensor(t) else t for t in tensors]
