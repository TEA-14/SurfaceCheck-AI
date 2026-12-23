import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from src import explore


class ExplorationTests(unittest.TestCase):
    def test_sampling_and_duplicates(self):
        with TemporaryDirectory() as tmp, patch.object(explore, "DATA", Path(tmp)):
            for folder, label in explore.LABELS.items():
                directory = Path(tmp) / folder
                directory.mkdir()
                for i in (0, 1, 2):
                    pixels = np.full((227, 227, 3), label * 100 + min(i, 1), np.uint8)
                    cv2.imwrite(str(directory / f"{i}.jpg"), pixels)
            groups = explore.candidates(Path(tmp))
            pool = explore.build_pool(groups, per_class=2)
            self.assertEqual(pool, explore.build_pool(groups, per_class=2))
            self.assertEqual(sorted(row[1] for row in pool), [0, 0, 1, 1])
            self.assertEqual(len({row[2] for row in pool}), 4)
            with self.assertRaises(ValueError):
                explore.build_pool(groups, per_class=3)

    def test_bad_inputs(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "unknown.jpg"
            image.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                explore.candidates(Path(tmp))
            with self.assertRaises(ValueError):
                explore.read_image(image)
            cv2.imwrite(str(image), np.zeros((10, 10, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                explore.read_image(image)


if __name__ == "__main__":
    unittest.main()
