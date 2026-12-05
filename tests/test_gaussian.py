import unittest
import numpy as np
from pclm import PCLM,replay,pixel_metrics
from pclm._readout import gaussian_weights
from PIL import Image

class GaussianChecks(unittest.TestCase):
    def test_fixed_weight_grids(self):
        for grid,cell in [(14,8),(16,7)]:
            weights=gaussian_weights(grid)
            self.assertGreater(float(weights.min()),0)
            np.testing.assert_array_equal(weights,weights[::-1,::-1])
            self.assertTrue(np.all(weights[:cell,:cell]==weights[0,0]))

    def test_no_implicit_global_view(self):
        with self.assertRaises(ValueError):replay(np.zeros((10,14,14),np.float32))

    def test_negative_and_constant_fields(self):
        for value in [-.5,0,.5]:
            result=replay(np.full((9,14,14),value,np.float32))
            np.testing.assert_allclose(result,value,atol=3e-8,rtol=0)

    def test_global_preserves_direct_bilinear(self):
        score=np.arange(196,dtype=np.float32).reshape(14,14)
        direct=np.asarray(Image.fromarray(score).resize((224,224),Image.Resampling.BILINEAR))
        np.testing.assert_array_equal(replay(score[None],boxes=[(0,0,224,224)]),direct)

    def test_tied_peak_and_zero_threshold(self):
        mask=np.array([[1,0,255,1]],np.uint8);score=np.array([[0.,0.,1.,-1.]],np.float32)
        ap,pu,iou,first=pixel_metrics(score,mask)
        self.assertEqual(pu,.5);self.assertEqual(iou,1/3);self.assertEqual(first,1)

    def test_feature_api_matches_raw_replay(self):
        rng=np.random.default_rng(17);patch=rng.normal(size=(9,196,512)).astype(np.float32)
        centers={k:rng.normal(size=(1,512)).astype(np.float32) for k in ['fg','bg']}
        raw=((patch@centers['fg'].T).max(-1)-(patch@centers['bg'].T).max(-1)).reshape(9,14,14)
        np.testing.assert_array_equal(PCLM().localize(patch,centers),replay(raw))

if __name__=='__main__':unittest.main()
