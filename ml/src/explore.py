"""Build a repeatable inventory and a balanced pool for later splitting."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from random import Random

import cv2

DATA = Path(__file__).resolve().parents[2] / "data"
LABELS = {"Negative": 0, "Positive": 1}
SEED = 42


def candidates(root):
    groups = {0: [], 1: []}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        folder = path.parent.name
        if folder not in LABELS:
            raise ValueError(f"Unexpected label folder: {folder}")
        groups[LABELS[folder]].append(path)
    return groups


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (227, 227, 3):
        raise ValueError(f"Unreadable or unexpected dimensions: {path}")
    return image


def build_pool(groups, per_class=2000):
    rng = Random(SEED)
    rows = []
    seen = {}
    for label, paths in groups.items():
        count = 0
        for path in rng.sample(paths, len(paths)):
            image = read_image(path)
            digest = sha256(image.tobytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Conflicting labels: {path}")
                continue
            seen[digest] = label
            rows.append((path.relative_to(DATA).as_posix(), label, digest))
            count += 1
            if count == per_class:
                break
        if count != per_class:
            raise ValueError(f"Insufficient valid images for label {label}")
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    groups = candidates(DATA / "raw")
    print("Archive JPEG counts", {k: len(v) for k, v in groups.items()})
    rows = build_pool(groups)
    with (DATA / "pool.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["path", "label", "pixel_sha256"])
        writer.writerows(rows)
    print("Unique decoded images", Counter(row[1] for row in rows))
