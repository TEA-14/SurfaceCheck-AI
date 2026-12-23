import csv
import pytest
from collections import Counter
from ml.src.explore import DATA
from ml.src.train import partitions


@pytest.mark.skipif(not (DATA / "splits.csv").exists(), reason="Requires the local dataset split")
def test_group_and_teaching_separation():
    parts = partitions()
    hashes = set()
    for name, rows in parts.items():
        expected = 1400 if name == "train" else 300
        assert Counter(r["label"] for r in rows) == {"0":expected, "1":expected}
        for r in rows:
            assert r["pixel_sha256"] not in hashes
            hashes.add(r["pixel_sha256"])
    with (DATA / "pool.csv").open() as f:
        rows = list(csv.DictReader(f))
    training = {r["path"] for r in parts["train"]}
    for label in ("0","1"):
        first = [r["path"] for r in rows if r["label"] == label][:3]
        assert set(first) <= training

