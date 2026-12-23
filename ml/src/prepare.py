"""Group likely duplicates before splitting. Run with python -m ml.src.prepare."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

from .explore import DATA, LABELS, SEED, read_image

ART = DATA.parent / "ml/artifacts"
THRESHOLD = 0.96


def groups_of(thumbnails):
    # Normalized correlation removes mean brightness and contrast differences.
    x = np.stack(thumbnails).reshape(len(thumbnails), -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    parent = list(range(len(x)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(x), 256):
        scores = x[start : start + 256] @ x.T
        for i, j in zip(*np.where(scores >= THRESHOLD)):
            if start + i < j:
                parent[find(int(j))] = find(start + int(i))
    return [find(i) for i in range(len(x))]


def prepare():
    with (DATA / "pool.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter()
    seen, teaching, thumbs = set(), set(), []
    for i, row in enumerate(rows):
        path = DATA / row["path"]
        y = LABELS[path.parent.name]
        im = read_image(path)
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen or digest != row["pixel_sha256"] or int(row["label"]) != y:
            raise ValueError(f"Invalid pool entry {path}")
        seen.add(digest)
        if counts[y] < 3:
            teaching.add(i)
        counts[y] += 1
        thumbs.append(
            cv2.resize(
                cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                (32, 32),
                interpolation=cv2.INTER_AREA,
            )
        )
    if counts != {0: 2000, 1: 2000}:
        raise ValueError("Rebuild the balanced 4000-image pool")
    ids = groups_of(thumbs)
    groups = defaultdict(list)
    for i, g in enumerate(ids):
        groups[g].append(i)
    # Reserve mixed-label and teaching groups for training. Allocate whole
    # same-label groups to each holdout until both reach 300 per class.
    rng = np.random.default_rng(SEED)
    split = ["train"] * len(rows)
    for label in ("0", "1"):
        eligible = [
            g
            for g, idx in groups.items()
            if teaching.isdisjoint(idx) and all(rows[i]["label"] == label for i in idx)
        ]
        rng.shuffle(eligible)
        for part in ("validation", "test"):
            remaining = 300
            for g in eligible:
                members = groups[g]
                if split[members[0]] == "train" and len(members) <= remaining:
                    for i in members:
                        split[i] = part
                    remaining -= len(members)
                if not remaining:
                    break
            if remaining:
                raise ValueError("Cannot balance split without separating groups")
    with (DATA / "splits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "group", "split"])
        writer.writeheader()
        for r, g, s in zip(rows, ids, split):
            writer.writerow(dict(r, group=g, split=s))
    audit = dict(
        seed=SEED,
        correlation_threshold=THRESHOLD,
        groups=len(groups),
        multi_image_groups=sum(len(v) > 1 for v in groups.values()),
        counts={
            s: dict(Counter(r["label"] for r, t in zip(rows, split) if t == s))
            for s in sorted(set(split))
        },
    )
    ART.mkdir(exist_ok=True)
    (ART / "split.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    prepare()
