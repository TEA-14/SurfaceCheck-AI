"""Convert an OpenCV color image into a square grayscale patch."""
import cv2
import numpy as np

IMAGE_SIDE = 96


def preprocess_image(bgr: np.ndarray, side: int = IMAGE_SIDE) -> np.ndarray:
    """Return a side × side uint8 image. Expect OpenCV BGR channel order."""
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8:
        raise ValueError("Expected an 8-bit OpenCV image.")
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a nonempty image with three BGR channels.")
    if not isinstance(side, int) or side < 1:
        raise ValueError("Image side must be a positive integer.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Area averaging reduces aliasing when shrinking a larger patch.
    method = cv2.INTER_AREA if side <= min(gray.shape) else cv2.INTER_LINEAR
    return cv2.resize(gray, (side, side), interpolation=method)
