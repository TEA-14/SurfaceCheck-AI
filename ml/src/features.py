"""HOG descriptors shared by the lab, future training and inference."""
import numpy as np
from skimage.feature import hog

from .preprocessing import preprocess_image

CELL = 8
BLOCK = 2
BINS = 9


def extract_hog(gray: np.ndarray, *, visualize: bool = False):
    """Return a vector, or (vector, illustration) for the notebook."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("HOG expects one 8-bit grayscale channel.")
    if any(size < CELL * BLOCK or size % CELL for size in gray.shape):
        raise ValueError("Each side must fit a block and contain whole cells.")
    return hog(
        gray.astype(np.float32),
        orientations=BINS,
        pixels_per_cell=(CELL, CELL),
        cells_per_block=(BLOCK, BLOCK),
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=visualize,
    )


def image_features(bgr: np.ndarray) -> np.ndarray:
    """One fixed-size vector per color patch, independent of its label."""
    return extract_hog(preprocess_image(bgr))


def batch_features(images):
    """Scikit-learn transformer used during fitting and upload inference."""
    return np.stack([image_features(image) for image in images])
