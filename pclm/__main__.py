"""Build support centers, infer heatmaps, and evaluate pixel AP from local files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .core import (crop_boxes, heatmap, pixel_average_precision, prepare_mask,
                   source_balanced_centers, replay, pixel_metrics, convert_semantic_mask)

ROOT = Path(__file__).resolve().parents[1]


def configuration():
    return json.loads((Path(__file__).parent / "data/pclm_vit_b16.json").read_text())


def encoder(args, config):
    import torch
    from .model import GenericClassCenterClip
    torch.set_num_threads(2)
    spec = dict(config["backbone"], checkpoint=str(args.checkpoint))
    return GenericClassCenterClip(ROOT, spec, args.device, precision=config["precision"])


def features(model, images, layer):
    # The paper stores normalized features as FP16 and scores after FP32 reload.
    return (model.forward_to_layer(model.prepare(images), layer).cpu().numpy()
            .astype(np.float16).astype(np.float32))


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A file object prevents numpy silently appending .npz to the requested name.
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def build_supports(args):
    config = configuration()
    manifest = json.loads(args.supports.read_text())
    records = manifest["supports"]
    if not records:
        raise ValueError("At least one masked support is required")
    class_name = manifest["class_name"]
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("class_name must be a nonempty string")
    model = encoder(args, config)
    patches, masks = [], []
    for item in records:
        with Image.open(args.supports.parent / item["image"]) as source:
            image = source.convert("RGB")
        with Image.open(args.supports.parent / item["mask"]) as source:
            if source.size != image.size:
                raise ValueError("Each support image and mask must share their original size")
            mask = prepare_mask(np.asarray(source), config["canvas_size"], item.get("class_id"))
        patches.append(features(model, [image], config["backbone"]["feature_layer"])[0])
        masks.append(mask)
    centers = source_balanced_centers(patches, masks, config["backbone"]["patch_grid"])
    save_npz(args.output, **centers, class_name=np.array(class_name),
             support_count=np.array(len(records)),
             checkpoint_sha256=np.array(config["backbone"]["sha256"]),
             feature_layer=np.array(config["backbone"]["feature_layer"]),
             format_version=np.array(1))
    print(json.dumps({"output": str(args.output.resolve()), "class_name": class_name,
                      "support_count": len(records)}, indent=2))


def predict(args):
    config = configuration()
    with np.load(args.centers, allow_pickle=False) as archive:
        if int(archive["format_version"]) != 1:
            raise ValueError("Unsupported center format")
        if str(archive["checkpoint_sha256"]) != config["backbone"]["sha256"]:
            raise ValueError("Center checkpoint differs from the configured backbone")
        if int(archive["feature_layer"]) != config["backbone"]["feature_layer"]:
            raise ValueError("Center feature layer differs from the configured backbone")
        centers = {region: archive[region].astype(np.float32) for region in ("fg", "bg")}
        class_name, support_count = str(archive["class_name"]), int(archive["support_count"])
    model = encoder(args, config)
    with Image.open(args.image) as source:
        canvas = source.convert("RGB").resize(
            (config["canvas_size"],) * 2, Image.Resampling.BICUBIC)
    boxes = ([(0, 0, config["canvas_size"], config["canvas_size"])] if args.views == "global"
             else crop_boxes(config["canvas_size"], config["window_size"], config["window_stride"]))
    images = [canvas.crop(box) for box in boxes]
    patches = features(model, images, config["backbone"]["feature_layer"])
    score = heatmap(patches, centers, boxes, config["backbone"]["patch_grid"],
                    config["canvas_size"], config["smoothing_width"],
                    config['score_interpolation'],config['fusion'],config['gaussian_sigma'])
    save_npz(args.output, score=score, class_name=np.array(class_name),
             support_count=np.array(support_count), views=np.array(args.views),
             checkpoint_sha256=np.array(config["backbone"]["sha256"]),
             feature_layer=np.array(config["backbone"]["feature_layer"]),
             smoothing_width=np.array(config['smoothing_width']),
             interpolation=np.array(config['score_interpolation']),
             fusion=np.array(config['fusion'] if args.views=='overlap9' else 'none'),
             gaussian_sigma=np.array(config['gaussian_sigma']))
    print(json.dumps({"output": str(args.output.resolve()), "shape": list(score.shape),
                      "class_name": class_name, "views": args.views,
                      "score_min": float(score.min()), "score_max": float(score.max())}, indent=2))


def replay_command(args):
    with np.load(args.input,allow_pickle=False) as z:raw=z[args.key].astype(np.float32)
    if args.bank is not None:
        if raw.ndim!=4:raise ValueError('--bank requires a banks x views x grid x grid tensor')
        if not 0 <= args.bank < raw.shape[0]:
            raise ValueError(f'--bank must be between 0 and {raw.shape[0] - 1}')
        raw=raw[args.bank]
    if args.drop_global:
        if raw.ndim < 3 or raw.shape[-3]!=10:
            raise ValueError('--drop-global requires (...,10,grid,grid) with exactly ten saved views')
        raw=raw[...,1:,:,:]
    boxes=[(0,0,224,224)] if args.views=='global' else crop_boxes()
    score=replay(raw,boxes=boxes)
    readout='none/bilinear/Gaussian sigma0.5' if args.views=='overlap9' else 'none/bilinear/global'
    save_npz(args.output,score=score,readout=np.array(readout),views=np.array(args.views))
    print(json.dumps({'output':str(args.output.resolve()),'shape':list(score.shape),'readout':readout}))


def evaluate(args):
    config = configuration()
    if args.manifest:
        if args.score or args.mask or args.class_id is not None:
            raise ValueError("Use either --manifest or the single-query arguments")
        records = json.loads(args.manifest.read_text())["queries"]
        base = args.manifest.parent
    else:
        if not args.score or not args.mask:
            raise ValueError("Supply --score and --mask, or --manifest")
        records = [{"score": str(args.score.resolve()), "mask": str(args.mask.resolve()),
                    "class_id": args.class_id}]
        base = Path.cwd()
    if not records:
        raise ValueError("At least one query is required")
    rows = []
    for index, item in enumerate(records):
        with np.load(base / item["score"], allow_pickle=False) as archive:
            score = archive["score"].astype(np.float32)
        with Image.open(base / item["mask"]) as source:
            mask = prepare_mask(np.asarray(source), config["canvas_size"], item.get("class_id"))
        metrics=pixel_metrics(score,mask)
        ap = float(metrics[0])
        known = mask != 255
        fraction = float(np.sum(mask == 1) / np.sum(known))
        rows.append({"id": item.get("id", str(index)), "pixel_ap": ap,
                     "P_U":float(metrics[1]),"IoU0":float(metrics[2]),"P_first":float(metrics[3]),
                     "foreground_fraction_known": fraction,
                     "foreground_fraction_canvas": float(np.sum(mask == 1) / mask.size)})
    result = {"queries": len(rows), "mean_pixel_ap": float(np.mean([r["pixel_ap"] for r in rows])),
              "mean_pixel_ap_percent": float(100 * np.mean([r["pixel_ap"] for r in rows])),
              "per_query": rows}
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


def convert_mask_command(args):
    with Image.open(args.input) as source:
        mask = convert_semantic_mask(np.asarray(source), args.dataset, args.class_ids)
    if args.output.suffix.lower() != '.png':
        raise ValueError('Use a .png output to preserve exact integer mask labels')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output)
    print(json.dumps({'output': str(args.output.resolve()), 'shape': list(mask.shape),
                      'labels': [int(v) for v in np.unique(mask)]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-supports", help="Create one class's support centers")
    build.add_argument("--supports", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.set_defaults(run=build_supports)
    infer = commands.add_parser("predict", help="Write a signed 224 by 224 heatmap")
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--centers", type=Path, required=True)
    infer.add_argument("--views", choices=("overlap9", "global"), default="overlap9")
    infer.add_argument("--output", type=Path, required=True)
    infer.set_defaults(run=predict)
    for command in (build, infer):
        command.add_argument("--checkpoint", type=Path, required=True,
                             help="Local official OpenAI ViT-B/16 checkpoint")
        command.add_argument("--device", default="cpu", help="cpu or cuda:0")
    evaluate_parser = commands.add_parser("evaluate", help="Pixel AP, excluding mask value 255")
    evaluate_parser.add_argument("--manifest", type=Path)
    evaluate_parser.add_argument("--score", type=Path)
    evaluate_parser.add_argument("--mask", type=Path)
    evaluate_parser.add_argument("--class-id", type=int)
    evaluate_parser.add_argument("--output", type=Path)
    evaluate_parser.set_defaults(run=evaluate)
    replay_parser=commands.add_parser('replay',help='Reconstruct raw patch scores without an encoder or checkpoint')
    replay_parser.add_argument('--input',type=Path,required=True)
    replay_parser.add_argument('--key',default='raw_scores')
    replay_parser.add_argument('--bank',type=int)
    replay_parser.add_argument('--drop-global',action='store_true',help='Explicitly remove first view from a ten-view cache')
    replay_parser.add_argument('--views',choices=('overlap9','global'),default='overlap9')
    replay_parser.add_argument('--output',type=Path,required=True)
    replay_parser.set_defaults(run=replay_command)
    convert = commands.add_parser('convert-mask', help='Convert VOC/ADE20K/Pets labels to 0/1/255')
    convert.add_argument('--input', type=Path, required=True)
    convert.add_argument('--output', type=Path, required=True)
    convert.add_argument('--dataset', choices=('voc', 'ade20k', 'pets'), required=True)
    convert.add_argument('--class-ids', type=int, nargs='+')
    convert.set_defaults(run=convert_mask_command)
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
