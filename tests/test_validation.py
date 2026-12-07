"""Public error contracts and dataset label conversion, without GPU or datasets."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from pclm import replay, pixel_metrics
from pclm._readout import fuse_dense_maps, gaussian_weights, project_gaussian
from pclm.core import convert_semantic_mask, source_balanced_centers


class InputValidationChecks(unittest.TestCase):
    def test_invalid_fusion_is_rejected_even_with_optimized_python(self):
        script = """
import numpy as np
from pclm import replay
from pclm._readout import fuse_dense_maps, project_gaussian
calls = [lambda: replay(np.zeros((9,14,14)),fusion='guassian'),
         lambda: replay(np.zeros((1,14,14)),boxes=[(0,0,224,224)],fusion='max'),
         lambda: project_gaussian(np.zeros((9,14,14)),fusion='max'),
         lambda: fuse_dense_maps(np.zeros((9,112,112)),fusion='max')]
for call in calls:
    try: call()
    except ValueError as error:
        if 'fusion' not in str(error): raise
    else: raise RuntimeError('Invalid fusion was silently accepted')
print('four invalid fusion cases rejected')
"""
        process = subprocess.run([sys.executable, '-O', '-c', script],
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('four invalid fusion cases rejected', process.stdout)

    def test_mean_does_not_consult_gaussian_sigma(self):
        raw = np.arange(9 * 14 * 14, dtype=np.float32).reshape(9, 14, 14)
        expected = replay(raw, fusion='mean')
        for sigma in (0, -1, float('nan')):
            np.testing.assert_array_equal(replay(raw, fusion='mean', sigma=sigma), expected)

    def test_gaussian_rejects_invalid_or_unrepresentable_weights(self):
        for sigma in (0, -1, float('nan'), float('inf'), 1e-20):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                gaussian_weights(sigma=sigma)
        for grid in (0, -1, 14.5):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                gaussian_weights(grid_size=grid)

    def test_raw_dimensions_and_finite_values(self):
        for raw in (np.zeros((14,14)), np.zeros((9,14,13)),
                    np.zeros((0,9,14,14)), np.full((9,14,14), np.nan)):
            with self.subTest(shape=raw.shape), self.assertRaises(ValueError):
                project_gaussian(raw)
        with self.assertRaises(ValueError):
            fuse_dense_maps(np.full((9,112,112), np.inf))

    def test_footprints_bounds_and_full_coverage(self):
        for boxes in ([(0,0,112,112)], [(0,0,225,112)], [(0,0,112.5,112)],
                      [(0,0,112)], []):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                fuse_dense_maps(np.zeros((len(boxes),112,112)), boxes=boxes)
        with self.assertRaises(ValueError):
            fuse_dense_maps(np.zeros((9,111,112)))
        with self.assertRaises(ValueError):
            replay(np.zeros((9,14,14)), canvas_size=0)

    def test_empty_foreground_and_known_nonfinite_scores_are_clear_errors(self):
        for mask in (np.zeros((2,2), np.uint8), np.full((2,2),255,np.uint8)):
            with self.assertRaisesRegex(ValueError, 'foreground'):
                pixel_metrics(np.zeros((2,2)), mask)
        with self.assertRaisesRegex(ValueError, 'finite'):
            pixel_metrics([[float('nan'), 0]], [[1, 0]])
        # Unknown pixels are excluded, even if their score is nonfinite.
        np.testing.assert_array_equal(pixel_metrics([[1, float('nan')]], [[1,255]]),
                                      [1,1,1,1])

    def test_nearly_cancelled_class_mean_is_rejected(self):
        masks = [np.array([[1,0],[0,0]],np.uint8)] * 2
        for epsilon in (0., 1e-14):
            patches = [np.array([[sign,epsilon],[0,1],[0,1],[0,1]],np.float32)
                       for sign in (1,-1)]
            with self.subTest(epsilon=epsilon), self.assertRaisesRegex(ValueError, 'Degenerate fg'):
                source_balanced_centers(patches,masks,patch_grid=2,canvas_size=2)

    def test_replay_cli_reports_invalid_bank_and_drop_global_without_traceback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for raw, flags, expected in (
                    (np.zeros((1,9,14,14)), ['--bank','5'], '--bank must be'),
                    (np.zeros((1,9,14,14)), ['--bank','-1'], '--bank must be'),
                    (np.zeros((14,14)), ['--drop-global'], '--drop-global requires')):
                np.savez(root/'raw.npz',raw_scores=raw)
                process = subprocess.run([sys.executable,'-m','pclm','replay',
                    '--input',str(root/'raw.npz'),'--output',str(root/'out.npz'),*flags],
                    capture_output=True,text=True)
                self.assertEqual(process.returncode,2,process.stderr)
                self.assertIn(expected,process.stderr)
                self.assertNotIn('Traceback',process.stderr)


class DatasetMaskChecks(unittest.TestCase):
    def test_ade_void_and_category_union(self):
        original = np.array([[0,13,90],[142,144,1]],np.uint8)
        np.testing.assert_array_equal(convert_semantic_mask(original,'ade20k',[13]),
                                      [[255,1,0],[0,0,0]])
        np.testing.assert_array_equal(convert_semantic_mask(original,'ade20k',[90,142,144]),
                                      [[255,0,1],[1,1,0]])

    def test_voc_background_and_ignore_are_preserved(self):
        np.testing.assert_array_equal(convert_semantic_mask(
            np.array([[0,7],[255,3]],np.uint8),'voc',[7]), [[0,1],[255,0]])

    def test_pets_trimap_and_invalid_original_labels(self):
        np.testing.assert_array_equal(convert_semantic_mask(
            np.array([[1,2,3]],np.uint8),'pets'), [[1,0,255]])
        invalid = [(np.array([[0,1]],np.uint8),'pets',None),
                   (np.array([[1,2]],np.uint8),'pets',[1]),
                   (np.array([[0,13]],np.uint8),'ade20k',[0]),
                   (np.array([[0,13]],np.uint8),'ade20k',[]),
                   (np.array([[0,151]],np.uint8),'ade20k',[13])]
        for mask,dataset,ids in invalid:
            with self.subTest(dataset=dataset,ids=ids),self.assertRaises(ValueError):
                convert_semantic_mask(mask,dataset,ids)

    def test_mask_cli_and_canvas_fraction_use_distinct_denominators(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(np.array([[13,0],[1,1]],np.uint8)).save(root/'ade.png')
            process = subprocess.run([sys.executable,'-m','pclm','convert-mask',
                '--input',str(root/'ade.png'),'--output',str(root/'mask.png'),
                '--dataset','ade20k','--class-ids','13'],capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            np.testing.assert_array_equal(np.asarray(Image.open(root/'mask.png')),[[1,255],[0,0]])
            np.savez(root/'score.npz',score=np.ones((224,224),np.float32))
            process = subprocess.run([sys.executable,'-m','pclm','evaluate',
                '--score',str(root/'score.npz'),'--mask',str(root/'mask.png')],
                capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            row = json.loads(process.stdout)['per_query'][0]
            self.assertAlmostEqual(row['foreground_fraction_known'],1/3)
            self.assertAlmostEqual(row['foreground_fraction_canvas'],1/4)
            self.assertAlmostEqual(row['pixel_ap'],1/3)


if __name__ == '__main__':
    unittest.main()
