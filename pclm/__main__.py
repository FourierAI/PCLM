"""Build support centers, infer heatmaps, and evaluate pixel AP from local files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .core import (crop_boxes, heatmap, pixel_average_precision, prepare_mask,
                   source_balanced_centers)

ROOT = Path(__file__).resolve().parents[1]


def configuration():
    return json.loads((ROOT / "configs/pclm_vit_b16.json").read_text())


def encoder(args, config):
    import torch
    from .model import GenericClassCenterClip
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    spec = dict(config["backbone"], checkpoint=str(args.checkpoint))
    return GenericClassCenterClip(ROOT, spec, args.device)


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
                    config["canvas_size"], config["smoothing_width"])
    save_npz(args.output, score=score, class_name=np.array(class_name),
             support_count=np.array(support_count), views=np.array(args.views),
             checkpoint_sha256=np.array(config["backbone"]["sha256"]),
             feature_layer=np.array(config["backbone"]["feature_layer"]))
    print(json.dumps({"output": str(args.output.resolve()), "shape": list(score.shape),
                      "class_name": class_name, "views": args.views,
                      "score_min": float(score.min()), "score_max": float(score.max())}, indent=2))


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
        ap = pixel_average_precision(score, mask)
        known = mask != 255
        fraction = float(np.sum(mask == 1) / np.sum(known))
        rows.append({"id": item.get("id", str(index)), "pixel_ap": ap,
                     "foreground_fraction_known": fraction})
    result = {"queries": len(rows), "mean_pixel_ap": float(np.mean([r["pixel_ap"] for r in rows])),
              "mean_pixel_ap_percent": float(100 * np.mean([r["pixel_ap"] for r in rows])),
              "per_query": rows}
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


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
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
