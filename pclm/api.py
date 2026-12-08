"""Public feature-level and optional RGB-image localization API."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .core import crop_boxes, heatmap, prepare_mask, source_balanced_centers, replay

def default_config():
    return json.loads((Path(__file__).parent/'data/pclm_vit_b16.json').read_text())

class PCLM:
    """A frozen encoder with one foreground/background prototype pair per class.

    Supply an encoder only for RGB operations. Feature-level fit/localize and raw
    replay need no checkpoint. Encoder features retain the FP16->FP32 roundtrip.
    """
    def __init__(self, encoder=None, config=None):
        self.encoder=encoder;self.config=default_config() if config is None else config
        self.centers=None

    @classmethod
    def from_checkpoint(cls, checkpoint, device='cpu'):
        from .model import GenericClassCenterClip
        config=default_config();spec=dict(config['backbone'],checkpoint=str(checkpoint))
        return cls(GenericClassCenterClip(Path(__file__).parent,spec,device,
                   precision=config['precision']),config)

    def _encode(self, images):
        if self.encoder is None:raise ValueError('RGB input requires an encoder; use from_checkpoint')
        import torch
        with torch.no_grad():
            z=self.encoder.forward_to_layer(self.encoder.prepare(images),self.config['backbone']['feature_layer'])
        return z.detach().cpu().numpy().astype(np.float16).astype(np.float32)

    def fit(self, support_patches, masks):
        """Fit from K projected unit-token arrays[K,g*g,D] and K masks0/1/255."""
        self.centers=source_balanced_centers(support_patches,masks,
            self.config['backbone']['patch_grid'],self.config['canvas_size'])
        return self

    def fit_images(self, images, masks):
        """Fit prototypes from RGB supports using the frozen image encoder."""
        images=list(images);masks=list(masks)
        if len(images)!=len(masks) or not images:raise ValueError('Provide matching nonempty support images and masks')
        for image,mask in zip(images,masks):
            if np.asarray(image).shape[:2]!=np.asarray(mask).shape[:2]:raise ValueError('Support image and mask sizes must match')
        # Preserve original support encoding: one image per forward.
        return self.fit([self._encode([im])[0] for im in images],masks)

    def localize(self, query_patches, centers=None, boxes=None):
        """Localize from nine local token grids, or explicitly supplied view boxes.

        External fg/bg centers must each have shape [1, dimension]. Real array-like
        inputs are converted to FP32 before scoring, without renormalization.
        """
        centers=self.centers if centers is None else centers
        if centers is None:raise ValueError('Call fit or supply centers')
        cfg=self.config;boxes=crop_boxes(cfg['canvas_size'],cfg['window_size'],cfg['window_stride']) if boxes is None else boxes
        return heatmap(query_patches,centers,boxes,cfg['backbone']['patch_grid'],cfg['canvas_size'],
                       cfg['smoothing_width'],cfg['score_interpolation'],cfg['fusion'],cfg['gaussian_sigma'])

    def localize_image(self,image,centers=None,views='overlap9'):
        if views not in ('overlap9','global'):raise ValueError('views must be overlap9 or global')
        image=image if isinstance(image,Image.Image) else Image.fromarray(image)
        cfg=self.config;canvas=image.convert('RGB').resize((cfg['canvas_size'],)*2,Image.Resampling.BICUBIC)
        boxes=([(0,0,cfg['canvas_size'],cfg['canvas_size'])] if views=='global' else crop_boxes(cfg['canvas_size'],cfg['window_size'],cfg['window_stride']))
        return self.localize(self._encode([canvas.crop(box) for box in boxes]),centers,boxes)

    @staticmethod
    def replay(raw_scores, **kwargs):
        return replay(raw_scores,**kwargs)
