"""Run from the repo root with python -m ml.src.train."""

import csv
import json
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .explore import DATA, SEED, read_image
from .features import batch_features
from .prepare import ART


def partitions():
    with (DATA / "splits.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for row in rows:
        if groups.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("Group crosses partitions")
    return {
        s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")
    }


def train():
    warnings.simplefilter("error", ConvergenceWarning)
    parts = partitions()
    hog = FunctionTransformer(batch_features, validate=False)

    def matrix(name):
        rows = parts[name]
        X = hog.transform(read_image(DATA / r["path"]) for r in rows)
        return X, np.array([int(r["label"]) for r in rows])

    X, y = matrix("train")
    Xv, yv = matrix("validation")
    scaler = StandardScaler().fit(X)
    X, Xv = scaler.transform(X), scaler.transform(Xv)
    scores = {}
    best = None
    for alpha in (1000, 100, 10):
        clf = LogisticRegression(
            alpha=alpha, solver="lbfgs", max_iter=1500, random_state=SEED
        )
        clf.fit(X, y)
        score = float(f1_score(yv, clf.predict(Xv)))
        if best is None or score > max(scores.values()):
            best = clf
        scores[alpha] = score
    pipeline = Pipeline([("hog", hog), ("scale", scaler), ("logistic", best)])
    joblib.dump(pipeline, ART / "model.joblib", compress=3)
    info = dict(
        name="Logistic Regression",
        version="1.0.0",
        features="HOG · 96 × 96 grayscale",
        feature_count=X.shape[1],
        classes=["No crack", "Crack"],
        training_samples=len(y),
        dataset="Concrete Crack Images for Classification · Mendeley Data v2",
        source="https://doi.org/10.17632/5y9wdsg2zt.2",
        validation_f1=scores,
        selected_alpha=best.alpha,
        threshold=0.5,
        limitations=[
            "Patch-level test. Original photograph groups are unknown.",
            "Shadows, joints and surface texture can resemble cracks.",
            "Thin cracks may disappear during resizing. Use square close-ups of concrete.",
            "Scores are model estimates. No structural safety assessment or crack localization.",
        ],
    )
    (ART / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(scores, best.alpha)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        train()
