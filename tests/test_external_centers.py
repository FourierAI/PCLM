"""External centers must obey the same FP32 scoring policy as fitted centers."""
import unittest
import numpy as np

from pclm import PCLM
from pclm.core import heatmap, source_balanced_centers


class ExternalCenterChecks(unittest.TestCase):
    def setUp(self):
        q = np.float32(np.sqrt(.5))
        self.patches = np.zeros((9, 196, 512), dtype=np.float32)
        self.patches[:, :, 0] = q
        self.patches[:, ::2, 1] = q
        self.patches[:, 1::2, 1] = -q
        self.centers = {name: np.zeros((1, 512), np.float64) for name in ('fg', 'bg')}
        self.centers['fg'][0, :2] = [1., 2. ** -25]
        self.centers['fg'] /= np.linalg.norm(self.centers['fg'])
        self.centers['bg'][0, 0] = 1.

    def test_fp64_centers_are_converted_before_dot_products(self):
        # FP64 dot products followed by an FP32 cast produce nonzero margins here.
        # Canonical FP32 dot products round both terms to the same value.
        raw64 = (self.patches @ self.centers['fg'].T
                 - self.patches @ self.centers['bg'].T).astype(np.float32)
        self.assertGreater(float(np.abs(raw64).max()), 0.)
        score = PCLM().localize(self.patches, centers=self.centers)
        self.assertEqual(score.dtype, np.float32)
        np.testing.assert_array_equal(score, np.zeros((224, 224), np.float32))

    def test_list_centers_match_arrays_without_mutating_inputs(self):
        original = {name: value.copy() for name, value in self.centers.items()}
        arrays = {name: value.astype(np.float32) for name, value in self.centers.items()}
        lists = {name: value.tolist() for name, value in self.centers.items()}
        expected = PCLM().localize(self.patches, centers=arrays)
        np.testing.assert_array_equal(PCLM().localize(self.patches, centers=lists), expected)
        for name in self.centers:
            np.testing.assert_array_equal(self.centers[name], original[name])
            self.assertEqual(self.centers[name].dtype, np.float64)

    def test_invalid_centers_raise_clear_value_errors(self):
        patches = np.ones((1, 1, 2), np.float32)
        kwargs = dict(boxes=[(0, 0, 1, 1)], patch_grid=1, canvas_size=1)
        for invalid in ([1., 0.], [[1., 0., 0.]], [[np.nan, 0.]],
                        [[np.inf, 0.]], [[1e100, 0.]], [['invalid', 0.]],
                        [[1j, 0.]], None):
            for region in ('fg', 'bg'):
                centers = {'fg': [[1., 0.]], 'bg': [[0., 1.]]}
                centers[region] = invalid
                with self.subTest(region=region, invalid=invalid), self.assertRaises(ValueError):
                    heatmap(patches, centers, **kwargs)
        with self.assertRaisesRegex(ValueError, 'bg center'):
            heatmap(patches, {'fg': [[1., 0.]]}, **kwargs)

    def test_zero_per_support_region_retains_epsilon_semantics(self):
        mask = np.array([[1, 1], [0, 0]], np.uint8)
        first = np.array([[1, 0], [-1, 0], [0, 1], [0, 1]], np.float32)
        second = np.tile(np.array([0, 1], np.float32), (4, 1))
        centers = source_balanced_centers([first, second], [mask, mask],
                                          patch_grid=2, canvas_size=2)
        for center in centers.values():
            np.testing.assert_array_equal(center, [[0., 1.]])


if __name__ == '__main__':
    unittest.main()
