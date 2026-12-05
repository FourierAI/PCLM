"""Canonical PCLM readout: raw margins, PIL bilinear, normalized fixed weights.

No smoothing, score rescaling, training, or additional visual encoding is used.
Both score and weight grids are registered to the same local window footprint.
"""
from functools import lru_cache

import numpy as np
from PIL import Image

DEFAULT_SIGMA = 0.5
LOCAL_BOXES = tuple((x, y, x + 112, y + 112)
                    for y in (0, 56, 112) for x in (0, 56, 112))
METRICS = ('AP', 'P_U', 'IoU0', 'P_first')
CONFIG = {
    'smoothing': 'none', 'score_interpolation': 'PIL mode-F bilinear',
    'fusion': 'normalized fixed Gaussian weighted mean', 'sigma': DEFAULT_SIGMA,
    'weight_coordinates': '2*(j+0.5)/g-1 at patch centers',
    'weight_interpolation': 'nearest', 'arithmetic': 'sequential window FP32',
    'per_window_score_rescaling': False,
}


@lru_cache(maxsize=64)
def gaussian_weights(grid_size=14, height=112, width=112, sigma=DEFAULT_SIGMA):
    """Positive fixed window-local weights; nearest expansion of patch centers."""
    assert grid_size > 0 and height > 0 and width > 0 and sigma > 0
    axis = 2 * (np.arange(grid_size, dtype=np.float64) + .5) / grid_size - 1
    grid = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2)
                  / (2 * sigma ** 2)).astype(np.float32)
    dense = np.asarray(Image.fromarray(grid).resize(
        (width, height), Image.Resampling.NEAREST), dtype=np.float32)
    assert np.isfinite(dense).all() and (dense > 0).all()
    dense.setflags(write=False)
    return dense


def fuse_dense_maps(local_maps, boxes=LOCAL_BOXES, grid_size=14,
                    canvas_size=224, fusion='gaussian', sigma=DEFAULT_SIGMA):
    """Fuse (..., views, height, width) maps without changing their reconstruction.

This entry also permits a comparator's native interpolation to remain intact.
Boxes use integer half-open (x0,y0,x1,y1) canvas coordinates in fixed input order.
"""
    maps = np.asarray(local_maps, dtype=np.float32)
    boxes = tuple(tuple(int(v) for v in box) for box in boxes)
    assert maps.ndim >= 3 and maps.shape[-3] == len(boxes) and len(boxes) > 0
    assert fusion in ('gaussian', 'mean') and np.isfinite(maps).all()
    height, width = maps.shape[-2:]
    total = np.zeros((*maps.shape[:-3], canvas_size, canvas_size), np.float32)
    denom = np.zeros((canvas_size, canvas_size), np.float32 if fusion == 'gaussian' else np.int16)
    weight = gaussian_weights(grid_size, height, width, sigma)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        assert 0 <= x0 < x1 <= canvas_size and 0 <= y0 < y1 <= canvas_size
        assert (y1 - y0, x1 - x0) == (height, width)
        local = maps[..., index, :, :]
        if fusion == 'gaussian':
            total[..., y0:y1, x0:x1] += local * weight
            denom[y0:y1, x0:x1] += weight
        else:
            total[..., y0:y1, x0:x1] += local
            denom[y0:y1, x0:x1] += 1
    assert (denom > 0).all(), 'All canvas pixels must be covered'
    result = (total / denom).astype(np.float32)
    assert np.isfinite(result).all()
    return result


def project_gaussian(raw, boxes=LOCAL_BOXES, canvas_size=224,
                     fusion='gaussian', sigma=DEFAULT_SIGMA):
    """Project (..., views, g, g) raw margins then fuse; no implicit global view.

For the usual cached (banks,10,g,g) tensor, pass raw[:,1:] explicitly. The
default nine boxes are112x112 on224 canvas. A16x16 L/14 grid uses7px weights;
the14x14 B/16 grid uses8px weights. PIL has no align_corners option.
"""
    raw = np.asarray(raw, dtype=np.float32)
    boxes = tuple(tuple(int(v) for v in box) for box in boxes)
    assert raw.ndim >= 3 and raw.shape[-2] == raw.shape[-1]
    assert raw.shape[-3] == len(boxes) and np.isfinite(raw).all()
    dimensions = {(box[3] - box[1], box[2] - box[0]) for box in boxes}
    assert len(dimensions) == 1, 'Use separate calls for differently sized views'
    height, width = next(iter(dimensions))
    flat = raw.reshape(-1, raw.shape[-1], raw.shape[-1])
    dense = np.stack([np.asarray(Image.fromarray(grid).resize(
        (width, height), Image.Resampling.BILINEAR), np.float32) for grid in flat])
    dense = dense.reshape(*raw.shape[:-2], height, width)
    return fuse_dense_maps(dense, boxes=boxes, grid_size=raw.shape[-1],
                           canvas_size=canvas_size, fusion=fusion, sigma=sigma)


def pixel_metrics(score, mask):
    """AP, exact-tie peak foreground fraction, IoU at>=0, first-known-peak hit."""
    score, mask = np.asarray(score, np.float32), np.asarray(mask)
    assert score.shape == mask.shape and set(np.unique(mask)) <= {0, 1, 255}
    known = mask != 255
    s, y = score[known], mask[known] == 1
    assert s.size and y.any() and np.isfinite(s).all()
    order = np.argsort(-s, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(s[order]) != 0), len(s) - 1]
    positive = np.cumsum(y[order], dtype=np.int64)[ends]
    ap = np.sum(np.diff(np.r_[0, positive]) * positive / (ends + 1)) / y.sum()
    prediction = s >= 0
    return np.array([ap, y[s == s.max()].mean(),
                     np.count_nonzero(prediction & y) / np.count_nonzero(prediction | y),
                     y[np.argmax(s)]], np.float64)
