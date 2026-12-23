import unittest

import numpy as np

from src.features import extract_hog, image_features
from src.preprocessing import preprocess_image


class FeatureTests(unittest.TestCase):
    def test_bgr_channels(self):
        blue = np.zeros((227, 227, 3), dtype=np.uint8)
        blue[:, :, 0] = 255
        gray = preprocess_image(blue)
        self.assertEqual(gray.shape, (96, 96))
        self.assertEqual(gray.dtype, np.uint8)
        self.assertTrue((gray == 29).all())

    def test_reject_invalid_input(self):
        for value in (None, np.empty((0, 2, 3), np.uint8),
                      np.zeros((10, 10), np.uint8), np.zeros((8, 8, 3))):
            with self.assertRaises(ValueError):
                preprocess_image(value)
        for shape in ((96, 96, 3), (8, 8), (95, 96)):
            with self.assertRaises(ValueError):
                extract_hog(np.zeros(shape, np.uint8))

    def test_flat_patch_has_no_gradients(self):
        self.assertTrue((extract_hog(np.full((48, 48), 128, np.uint8)) == 0).all())

    def test_stripe_features(self):
        image = np.full((227, 227, 3), 190, np.uint8)
        image[:, 90:110] = 55
        vector = image_features(image)
        illustration_vector, drawing = extract_hog(preprocess_image(image), visualize=True)
        self.assertEqual(vector.shape, (4356,))
        self.assertEqual(drawing.shape, (96, 96))
        self.assertEqual(extract_hog(preprocess_image(image, 48)).shape, (900,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertGreater(vector.max(), 0)
        np.testing.assert_array_equal(vector, illustration_vector)
        np.testing.assert_array_equal(vector, image_features(image))
        self.assertFalse(np.array_equal(vector, image_features(image.transpose(1, 0, 2))))


if __name__ == "__main__":
    unittest.main()
