"""Numerical PCLM operations, preserving the archived scorer's arithmetic."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from sklearn.metrics import average_precision_score
from ._readout import (project_gaussian, fuse_dense_maps, pixel_metrics,
                       _positive_integer, _validated_boxes, _validate_fusion)


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def normalized_centers(centers):
    centers = np.asarray(centers, dtype=np.float32)
    return centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)


def prepare_mask(mask, canvas_size=224, class_id=None):
    """Nearest resize a 0/1/255 mask; semantic class IDs are optional."""
    canvas_size = _positive_integer(canvas_size, "canvas_size")
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("Masks must be single-channel class-index images")
    if class_id is not None:
        if int(class_id) in (0, 255):
            raise ValueError("The target class ID must differ from background/ignore")
        mask = np.where(mask == 255, 255, mask == int(class_id)).astype(np.uint8)
    if not set(np.unique(mask)).issubset({0, 1, 255}):
        raise ValueError("Use 0=background, 1=foreground, 255=ignored, or give class_id")
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
        (canvas_size, canvas_size), Image.Resampling.NEAREST))


def convert_semantic_mask(mask, dataset, class_ids=None):
    """Convert original label IDs to 0/1/255 without resizing or changing RGB.

    VOC: target IDs foreground, 255 ignored, all other IDs background.
    ADE20K: target-ID union foreground, 0 and 255 ignored.
    Oxford-IIIT Pets trimap: 1 foreground, 2 background, 3 ignored.
    Target IDs must follow the original dataset's indexed PNG convention.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("Semantic masks must be single-channel integer label images")
    if dataset == 'pets':
        if class_ids:
            raise ValueError("Pets trimaps do not take class IDs; label 1 is foreground")
        if not set(np.unique(mask)) <= {1, 2, 3}:
            raise ValueError("Original Pets trimaps must use labels 1, 2, and 3")
        return np.where(mask == 3, 255, mask == 1).astype(np.uint8)
    if dataset not in ('voc', 'ade20k'):
        raise ValueError("dataset must be 'voc', 'ade20k', or 'pets'")
    if class_ids is None:
        raise ValueError("Supply one or more original target class IDs")
    class_ids = tuple(class_ids)
    if not class_ids or any(isinstance(v, (bool, np.bool_)) or
                            not isinstance(v, (int, np.integer)) for v in class_ids):
        raise ValueError("Target class IDs must be a nonempty list of integers")
    upper = 150 if dataset == 'ade20k' else 20
    if any(not 1 <= v <= upper for v in class_ids):
        raise ValueError(f"{dataset} target class IDs must be between 1 and {upper}")
    if not set(np.unique(mask)) <= set(range(upper + 1)) | {255}:
        raise ValueError(f"Input contains labels outside the original {dataset} ID convention")
    ignore = (mask == 255) | ((mask == 0) if dataset == 'ade20k' else False)
    return np.where(ignore, 255, np.isin(mask, class_ids)).astype(np.uint8)


def patch_fractions(mask, patch_grid=14, canvas_size=224):
    patch_grid = _positive_integer(patch_grid, "patch_grid")
    canvas_size = _positive_integer(canvas_size, "canvas_size")
    if canvas_size % patch_grid:
        raise ValueError("Canvas must divide exactly into the patch grid")
    resized = prepare_mask(mask, canvas_size)
    width = canvas_size // patch_grid
    blocks = resized.reshape(patch_grid, width, patch_grid, width).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(patch_grid ** 2, width ** 2)
    return ((blocks == 1).mean(1).astype(np.float32),
            (blocks == 0).mean(1).astype(np.float32))


def source_balanced_centers(patches, masks, patch_grid=14, canvas_size=224):
    """Equal source weight after normalizing each masked region mean."""
    patch_grid = _positive_integer(patch_grid, "patch_grid")
    canvas_size = _positive_integer(canvas_size, "canvas_size")
    patches, masks = list(patches), list(masks)
    if not patches or len(patches) != len(masks):
        raise ValueError("Provide equally many nonempty support features and masks")
    source = {"fg": [], "bg": []}
    embedding_dim = None
    for patch, mask in zip(patches, masks):
        patch = np.asarray(patch, np.float32)
        if patch.ndim != 2 or patch.shape[0] != patch_grid ** 2 or patch.shape[1] == 0:
            raise ValueError("Support features must have shape [patch_grid**2, dimension]")
        if embedding_dim is None:
            embedding_dim = patch.shape[1]
        if patch.shape[1] != embedding_dim or not np.isfinite(patch).all():
            raise ValueError("Support feature dimensions must agree and be finite")
        weights = patch_fractions(mask, patch_grid, canvas_size)
        for region, weight in zip(("fg", "bg"), weights):
            if weight.sum() <= 0:
                raise ValueError("Each support must retain known foreground and background")
            source[region].append(normalize((patch * weight[:, None]).sum(0) / weight.sum()))
    centers = {}
    for region, values in source.items():
        mean = np.mean(values, axis=0)
        # Keep both historical normalizations for ordinary inputs. Below the
        # stabilizer, near-cancelled directions have no reliable unit direction.
        norm = float(np.linalg.norm(mean))
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError(f"Degenerate {region} class mean: norm must be at least 1e-12")
        centers[region] = normalized_centers([normalize(mean)])
    return centers


def crop_boxes(canvas_size=224, window_size=112, stride=56):
    canvas_size = _positive_integer(canvas_size, "canvas_size")
    window_size = _positive_integer(window_size, "window_size")
    stride = _positive_integer(stride, "stride")
    if not 0 < window_size <= canvas_size or stride <= 0:
        raise ValueError("Invalid canvas, window, or stride")
    positions = list(range(0, canvas_size - window_size + 1, stride))
    if positions[-1] != canvas_size - window_size:
        positions.append(canvas_size - window_size)
    return [(x, y, x + window_size, y + window_size) for y in positions for x in positions]


def project_patch_score(score, box, canvas_size=224):
    score = np.asarray(score, np.float32)
    if score.ndim != 2 or not np.isfinite(score).all():
        raise ValueError("Patch scores must be a finite two-dimensional array")
    x0, y0, x1, y1 = map(int, box)
    if not 0 <= x0 < x1 <= canvas_size or not 0 <= y0 < y1 <= canvas_size:
        raise ValueError("View box is outside the canvas")
    resized = np.asarray(Image.fromarray(score).resize(
        (x1 - x0, y1 - y0), Image.Resampling.NEAREST), dtype=np.float32)
    result = np.full((canvas_size, canvas_size), np.nan, np.float32)
    result[y0:y1, x0:x1] = resized
    return result


def coverage_mean(maps):
    values = np.stack([np.asarray(value, np.float32) for value in maps])
    valid = np.isfinite(values)
    count = valid.sum(0)
    if np.any(count == 0):
        raise ValueError("Views must cover the whole canvas")
    # Match the historical scorer: FP32 sum, integer coverage division, FP32 output.
    return (np.where(valid, values, 0.0).sum(0) / count).astype(np.float32)


def heatmap(patches, centers, boxes, patch_grid=14, canvas_size=224, smoothing=0,
            interpolation='bilinear', fusion='gaussian', sigma=.5):
    patches = np.asarray(patches, np.float32)
    if patches.ndim != 3 or patches.shape[:2] != (len(boxes), patch_grid ** 2):
        raise ValueError("Query features must have shape [views, patch_grid**2, dimension]")
    prepared_centers = {}
    for region in ("fg", "bg"):
        try:
            value = centers[region]
            if np.iscomplexobj(value):
                raise ValueError("Complex centers are not supported")
            with np.errstate(over='ignore', invalid='ignore'):
                center = np.asarray(value, dtype=np.float32)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"The {region} center must be a real FP32-convertible array") from error
        if center.shape != (1, patches.shape[-1]):
            raise ValueError("Exactly one foreground and one background center are required")
        if not np.isfinite(center).all():
            raise ValueError(f"The {region} center must be finite after FP32 conversion")
        prepared_centers[region] = center
    if smoothing < 0 or (smoothing and smoothing % 2 != 1):
        raise ValueError("Use smoothing=0 for none, or a positive odd width for an ablation")
    # Keep two dot products: reassociating z @ (fg-bg) can change tied FP32 scores.
    raw = ((patches @ prepared_centers["fg"].T).max(-1)
           - (patches @ prepared_centers["bg"].T).max(-1))
    score = np.asarray(raw, np.float32).reshape(len(boxes), patch_grid, patch_grid)
    if smoothing > 1:
        score = uniform_filter(score, size=(1, smoothing, smoothing), mode="nearest")
    result = replay(score, boxes=boxes, canvas_size=canvas_size,
                    interpolation=interpolation, fusion=fusion, sigma=sigma)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite heatmap")
    return result


def replay(raw_scores, boxes=None, canvas_size=224, interpolation='bilinear',
           fusion='gaussian', sigma=.5):
    """Reconstruct finite raw patch scores, without implicit global-view removal.

    Input shape is (..., views, grid, grid). Default expects exactly nine local
    views. A global input requires one full-canvas box explicitly. Global maps
    use their direct interpolation, without a redundant weight multiply/divide.
    """
    _validate_fusion(fusion)
    canvas_size = _positive_integer(canvas_size, "canvas_size")
    raw = np.asarray(raw_scores, np.float32)
    boxes = crop_boxes(canvas_size) if boxes is None else list(boxes)
    boxes = _validated_boxes(boxes, canvas_size)
    if raw.ndim < 3 or not raw.size or raw.shape[-3] != len(boxes) or not np.isfinite(raw).all():
        raise ValueError('Raw scores must be finite (...,views,grid,grid) matching boxes')
    if raw.shape[-2] != raw.shape[-1] or interpolation not in ('bilinear','nearest'):
        raise ValueError('Use square score grids and bilinear or nearest interpolation')
    resample = Image.Resampling.BILINEAR if interpolation == 'bilinear' else Image.Resampling.NEAREST
    if len(boxes) == 1 and tuple(boxes[0]) == (0,0,canvas_size,canvas_size):
        flat = raw[...,0,:,:].reshape(-1,raw.shape[-1],raw.shape[-1])
        dense = np.stack([np.asarray(Image.fromarray(s).resize((canvas_size,canvas_size),resample),np.float32) for s in flat])
        return dense.reshape(*raw.shape[:-3],canvas_size,canvas_size)
    if interpolation == 'bilinear':
        return project_gaussian(raw, boxes=boxes, canvas_size=canvas_size, fusion=fusion, sigma=sigma)
    shapes = {(y1-y0,x1-x0) for x0,y0,x1,y1 in boxes}
    if len(shapes) != 1:raise ValueError('View footprints must have equal dimensions')
    height,width = next(iter(shapes));flat=raw.reshape(-1,raw.shape[-1],raw.shape[-1])
    dense=np.stack([np.asarray(Image.fromarray(s).resize((width,height),resample),np.float32) for s in flat])
    return fuse_dense_maps(dense.reshape(*raw.shape[:-2],height,width),boxes=boxes,
                           grid_size=raw.shape[-1],canvas_size=canvas_size,fusion=fusion,sigma=sigma)


def pixel_average_precision(score, mask):
    score, mask = np.asarray(score, np.float32), np.asarray(mask)
    if score.shape != mask.shape or score.ndim != 2:
        raise ValueError("Score and mask must be two-dimensional and have the same shape")
    if not set(np.unique(mask)).issubset({0, 1, 255}):
        raise ValueError("Use 0=background, 1=foreground, 255=ignored")
    known = mask != 255
    if not np.isfinite(score[known]).all() or not np.any(mask[known] == 1):
        raise ValueError("Known scores must be finite and include foreground pixels")
    return float(average_precision_score((mask[known] == 1).astype(np.uint8), score[known]))
