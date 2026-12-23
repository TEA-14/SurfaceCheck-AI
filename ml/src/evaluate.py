"""One held-out pass. Plot from saved predictions without rerunning inference."""

import csv
import json
from hashlib import sha256
from time import perf_counter
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay,
    ConfusionMatrixDisplay,
)

from .train import partitions
from .prepare import ART
from .explore import DATA, read_image


def evaluate():
    file = ART / "model.joblib"
    model = joblib.load(file)
    rows = partitions()["test"]
    results = []
    for row in rows:
        image = read_image(DATA / row["path"])
        start = perf_counter()
        prob = float(model.predict_proba([image])[0, 1])
        ms = (perf_counter() - start) * 1000
        results.append((row["path"], int(row["label"]), prob, ms))
    with (DATA / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "actual", "crack_probability", "pipeline_ms"])
        writer.writerows(results)
    paths, y, scores, times = zip(*results)
    pred = (np.array(scores) >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    metrics = dict(
        accuracy=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred)),
        recall=float(recall_score(y, pred)),
        f1=float(f1_score(y, pred)),
        roc_auc=float(roc_auc_score(y, scores)),
        confusion_matrix=cm.tolist(),
        test_samples=len(y),
        median_ms=round(float(np.median(times)), 3),
        p95_ms=round(float(np.percentile(times, 95)), 3),
        model_sha256=sha256(file.read_bytes()).hexdigest(),
    )
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=["No crack", "Crack"]).plot(
        ax=axes[0], colorbar=False, cmap="BuGn"
    )
    RocCurveDisplay.from_predictions(
        y, scores, ax=axes[1], name="HOG + logistic regression"
    )
    fig.savefig(ART / "evaluation.png", dpi=140)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5))
    examples = []
    for ax, (a, b, title) in zip(
        axes,
        [
            (1, 1, "True positive"),
            (0, 0, "True negative"),
            (0, 1, "False positive"),
            (1, 0, "False negative"),
        ],
    ):
        ax.axis("off")
        idx = np.flatnonzero((np.array(y) == a) & (pred == b))
        if len(idx):
            # Median probability within this outcome to avoid picking extremes.
            i = sorted(idx, key=lambda j: scores[j])[len(idx) // 2]
            im = read_image(DATA / paths[i])
            ax.imshow(im[:, :, ::-1])
            ax.set_title(f"{title}\nP(crack) {scores[i]:.1%}")
            examples.append(dict(path=paths[i], outcome=title, probability=scores[i]))
    fig.text(
        0.5,
        0.04,
        "Adapted from Çağlar Fırat Özgenel · Mendeley Data v2 · CC BY 4.0 · doi.org/10.17632/5y9wdsg2zt.2",
        ha="center",
    )
    fig.savefig(ART / "examples.png", dpi=140)
    (ART / "examples.json").write_text(json.dumps(examples, indent=2))


if __name__ == "__main__":
    evaluate()
