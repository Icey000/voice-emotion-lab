import numpy as np

from .cache import LABELS


def summarize(truth, predicted):
    a, b = np.asarray(truth), np.asarray(predicted)
    for ids in (a, b):
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or (ids < 0).any() or (ids >= 5).any():
            raise ValueError("Expected integer class IDs 0–4")
    if a.shape != b.shape:
        raise ValueError("Mismatched prediction count")
    cm = np.bincount(a.astype(int)*5 + b, minlength=25).reshape(5, 5)
    support = cm.sum(axis=1)
    if (support == 0).any():
        raise ValueError("Five-class UAR needs at least one true example of every class")
    recall = cm.diagonal() / support
    f1 = 2 * cm.diagonal() / (cm.sum(axis=0) + support)
    return {"samples": len(a), "accuracy": float(cm.trace()/cm.sum()), "uar": float(recall.mean()),
            "macro_f1": float(f1.mean()), "recall": dict(zip(LABELS, recall.tolist())),
            "labels": LABELS, "confusion_true_by_predicted": cm.tolist()}
