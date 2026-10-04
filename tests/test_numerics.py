"""Data-free checks of mask semantics, source balance, coverage and AP ties."""
import unittest

import numpy as np

from pclm.core import (coverage_mean, crop_boxes, heatmap, patch_fractions,
                       pixel_average_precision, prepare_mask, project_patch_score,
                       source_balanced_centers)


class NumericalChecks(unittest.TestCase):
    def test_soft_mask_mass_and_ignored_pixels(self):
        mask = np.zeros((224, 224), np.uint8)
        mask[:8, :16] = 1
        mask[8:12, :16] = 255
        fg, bg = patch_fractions(mask)
        self.assertEqual(float(fg[0]), 0.5)
        self.assertEqual(float(bg[0]), 0.25)
        self.assertEqual(float(fg[1]), 0.0)
        self.assertEqual(float(bg[1]), 1.0)
        semantic = np.array([[7, 255], [0, 3]], np.uint8)
        np.testing.assert_array_equal(prepare_mask(semantic, 2, class_id=7),
                                      [[1, 255], [0, 0]])

    def test_source_balance_does_not_weight_by_region_size(self):
        # One source has one positive patch, the other has three; each source
        # contributes a unit region direction before the final mean.
        masks = [np.array([[1, 0], [0, 0]], np.uint8),
                 np.array([[1, 1], [1, 0]], np.uint8)]
        patches = [np.array([[1, 0], [0, -1], [0, -1], [0, -1]], np.float32),
                   np.array([[0, 1], [0, 1], [0, 1], [-1, 0]], np.float32)]
        centers = source_balanced_centers(patches, masks, patch_grid=2, canvas_size=2)
        expected = np.array([[1, 1]], np.float32) / np.sqrt(2)
        np.testing.assert_allclose(centers["fg"], expected, atol=1e-7)
        np.testing.assert_allclose(centers["bg"], -expected, atol=1e-7)
        self.assertGreater(abs(float(centers["fg"][0, 0]) - 1 / np.sqrt(10)), 0.3)

    def test_nine_window_projection_and_coverage(self):
        boxes = crop_boxes()
        self.assertEqual(len(boxes), 9)
        self.assertEqual(boxes[4], (56, 56, 168, 168))
        maps = [project_patch_score(np.full((14, 14), i), box)
                for i, box in enumerate(boxes)]
        fused = coverage_mean(maps)
        # Independent membership calculation at every pixel, including seams.
        expected = np.zeros((224, 224), np.float64)
        for y in range(224):
            for x in range(224):
                indices = [i for i, (x0, y0, x1, y1) in enumerate(boxes)
                           if x0 <= x < x1 and y0 <= y < y1]
                expected[y, x] = sum(indices) / len(indices)
        np.testing.assert_array_equal(fused, expected.astype(np.float32))
        with self.assertRaises(ValueError):
            coverage_mean(maps[:1])

    def test_nearest_projection_has_eight_pixel_local_cells(self):
        patch = np.arange(196, dtype=np.float32).reshape(14, 14)
        projected = project_patch_score(patch, (56, 56, 168, 168))
        self.assertTrue(np.isnan(projected[0, 0]))
        np.testing.assert_array_equal(projected[56:64, 56:64], np.zeros((8, 8)))
        self.assertEqual(float(projected[56, 64]), 1)
        self.assertEqual(float(projected[64, 56]), 14)

    def test_ap_groups_ties_and_excludes_ignore(self):
        mask = np.array([[1, 0, 1, 255]], np.uint8)
        score = np.array([[0.9, 0.9, 0.1, 999]], np.float32)
        self.assertAlmostEqual(pixel_average_precision(score, mask), 7 / 12)
        self.assertAlmostEqual(pixel_average_precision(np.zeros_like(score), mask), 2 / 3)
        permutation = [1, 0, 2, 3]
        self.assertEqual(pixel_average_precision(score, mask),
                         pixel_average_precision(score[:, permutation], mask[:, permutation]))

    def test_constant_contrast_survives_smoothing_and_fusion(self):
        patches = np.tile(np.array([[[0.25, 0.75]]], np.float32), (9, 196, 1))
        centers = {"fg": np.array([[1, 0]], np.float32),
                   "bg": np.array([[0, 1]], np.float32)}
        result = heatmap(patches, centers, crop_boxes())
        np.testing.assert_array_equal(result, np.full((224, 224), -0.5, np.float32))


if __name__ == "__main__":
    unittest.main()
