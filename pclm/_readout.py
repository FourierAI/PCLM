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


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _validated_boxes(boxes, canvas_size):
    canvas_size = _positive_integer(canvas_size, 'canvas_size')
    try:
        boxes = tuple(tuple(box) for box in boxes)
    except TypeError as error:
        raise ValueError('Boxes must contain four integer canvas coordinates') from error
    if not boxes:
        raise ValueError('At least one view box is required')
    for box in boxes:
        if len(box) != 4 or any(isinstance(v, (bool, np.bool_)) or
                               not isinstance(v, (int, np.integer)) for v in box):
            raise ValueError('Boxes must contain four integer canvas coordinates')
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= canvas_size and 0 <= y0 < y1 <= canvas_size):
            raise ValueError('View box is outside the canvas or has an empty footprint')
    return boxes


def _validate_fusion(fusion):
    if fusion not in ('gaussian', 'mean'):
        raise ValueError("fusion must be 'gaussian' or 'mean'")


@lru_cache(maxsize=64)
def gaussian_weights(grid_size=14, height=112, width=112, sigma=DEFAULT_SIGMA):
    """Positive fixed window-local weights; nearest expansion of patch centers."""
    grid_size = _positive_integer(grid_size, 'grid_size')
    height = _positive_integer(height, 'height')
    width = _positive_integer(width, 'width')
    if (not isinstance(sigma, (int, float, np.integer, np.floating)) or
            isinstance(sigma, (bool, np.bool_)) or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError('Gaussian sigma must be finite and positive')
    axis = 2 * (np.arange(grid_size, dtype=np.float64) + .5) / grid_size - 1
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        grid = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2)
                      / (2 * np.float64(sigma) ** 2)).astype(np.float32)
    dense = np.asarray(Image.fromarray(grid).resize(
        (width, height), Image.Resampling.NEAREST), dtype=np.float32)
    if not np.isfinite(dense).all() or not (dense > 0).all():
        raise ValueError('Gaussian sigma produces nonpositive or nonfinite FP32 weights')
    dense.setflags(write=False)
    return dense


def fuse_dense_maps(local_maps, boxes=LOCAL_BOXES, grid_size=14,
                    canvas_size=224, fusion='gaussian', sigma=DEFAULT_SIGMA):
    """Fuse (..., views, height, width) maps without changing their reconstruction.

    Boxes are integer half-open (x0,y0,x1,y1) canvas coordinates in input order.
    Every pixel must be covered. Sigma is used only for Gaussian fusion.
    """
    _validate_fusion(fusion)
    maps = np.asarray(local_maps, dtype=np.float32)
    boxes = _validated_boxes(boxes, canvas_size)
    if maps.ndim < 3 or maps.shape[-3] != len(boxes) or not maps.size:
        raise ValueError('Maps must have nonempty shape (...,views,height,width) matching boxes')
    if not np.isfinite(maps).all():
        raise ValueError('Local maps must be finite')
    height, width = maps.shape[-2:]
    if any((y1 - y0, x1 - x0) != (height, width) for x0, y0, x1, y1 in boxes):
        raise ValueError('Each local map must match its view footprint')
    if fusion == 'mean' and len(boxes) > np.iinfo(np.int16).max:
        raise ValueError('Uniform fusion supports at most 32767 views')
    total = np.zeros((*maps.shape[:-3], canvas_size, canvas_size), np.float32)
    denom = np.zeros((canvas_size, canvas_size), np.float32 if fusion == 'gaussian' else np.int16)
    weight = gaussian_weights(grid_size, height, width, sigma) if fusion == 'gaussian' else None
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        local = maps[..., index, :, :]
        if fusion == 'gaussian':
            total[..., y0:y1, x0:x1] += local * weight
            denom[y0:y1, x0:x1] += weight
        elif fusion == 'mean':
            total[..., y0:y1, x0:x1] += local
            denom[y0:y1, x0:x1] += 1
    if not (denom > 0).all():
        raise ValueError('All canvas pixels must be covered')
    result = (total / denom).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Fusion produced nonfinite FP32 scores')
    return result


def project_gaussian(raw, boxes=LOCAL_BOXES, canvas_size=224,
                     fusion='gaussian', sigma=DEFAULT_SIGMA):
    """Project (..., views, g, g) raw margins then fuse; no implicit global view.

    For the usual cached (banks,10,g,g) tensor, pass raw[:,1:] explicitly. The
    default nine boxes are 112x112 on a 224 canvas. A 16x16 L/14 grid uses 7px
    weights; the 14x14 B/16 grid uses 8px weights. PIL has no align_corners option.
    """
    _validate_fusion(fusion)
    raw = np.asarray(raw, dtype=np.float32)
    boxes = _validated_boxes(boxes, canvas_size)
    if raw.ndim < 3 or not raw.size or raw.shape[-2] != raw.shape[-1]:
        raise ValueError('Raw scores must have nonempty shape (...,views,grid,grid) with square grids')
    if raw.shape[-3] != len(boxes) or not np.isfinite(raw).all():
        raise ValueError('Raw scores must be finite and match the view boxes')
    dimensions = {(box[3] - box[1], box[2] - box[0]) for box in boxes}
    if len(dimensions) != 1:
        raise ValueError('Use separate calls for differently sized views')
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
    if score.ndim != 2 or score.shape != mask.shape:
        raise ValueError('Score and mask must be two-dimensional and have the same shape')
    if not set(np.unique(mask)) <= {0, 1, 255}:
        raise ValueError('Use 0=background, 1=foreground, 255=ignored')
    known = mask != 255
    s, y = score[known], mask[known] == 1
    if not s.size or not y.any():
        raise ValueError('Evaluation requires known foreground pixels after mask resizing')
    if not np.isfinite(s).all():
        raise ValueError('Scores at known mask pixels must be finite')
    order = np.argsort(-s, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(s[order]) != 0), len(s) - 1]
    positive = np.cumsum(y[order], dtype=np.int64)[ends]
    ap = np.sum(np.diff(np.r_[0, positive]) * positive / (ends + 1)) / y.sum()
    prediction = s >= 0
    return np.array([ap, y[s == s.max()].mean(),
                     np.count_nonzero(prediction & y) / np.count_nonzero(prediction | y),
                     y[np.argmax(s)]], np.float64)
