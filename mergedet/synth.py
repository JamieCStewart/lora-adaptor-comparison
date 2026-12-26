"""A tiny synthetic dataset in DIOR's layout and XML format, plus a tiny COCO val2017."""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mergedet.classes import DIOR_CLASSES

# The spellings used in DIOR's own XML files.
DIOR_SPELLING = {
    "expressway service area": "Expressway-Service-area",
    "expressway toll station": "Expressway-toll-station",
    "golf course": "golffield",
}
SIZE = 128
SPLIT_SIZES = {"train": 24, "val": 16, "test": 22}


def spelled(name):
    return DIOR_SPELLING.get(name, name.replace(" ", ""))


def _background(rng, w, h):
    coarse = rng.integers(40, 200, (6, 6, 3), dtype=np.uint8)
    return Image.fromarray(coarse).resize((w, h), Image.BICUBIC)


def _draw(draw, index, box):
    color = tuple(int(c) for c in np.array([index * 67 % 256, index * 131 % 256, index * 211 % 256]))
    x1, y1, x2, y2 = box
    if index % 3 == 0:
        draw.rectangle(box, fill=color, outline="white")
    elif index % 3 == 1:
        draw.ellipse(box, fill=color, outline="white")
    else:
        draw.polygon([(x1, y2), ((x1 + x2) // 2, y1), (x2, y2)], fill=color, outline="white")


def _boxes(pyrng, n, w, h):
    """n non-overlapping boxes, one per cell of a 2x2 grid."""
    cells = pyrng.sample([(0, 0), (1, 0), (0, 1), (1, 1)], n)
    out = []
    for cx, cy in cells:
        bw, bh = pyrng.randint(w // 6, w // 2 - 6), pyrng.randint(h // 6, h // 2 - 6)
        x = cx * w // 2 + pyrng.randint(1, w // 2 - bw - 2)
        y = cy * h // 2 + pyrng.randint(1, h // 2 - bh - 2)
        out.append((x, y, x + bw, y + bh))
    return out


def _xml(stem, objects):
    rows = "".join(
        f"\t<object>\n\t\t<name>{spelled(n)}</name>\n\t\t<pose>Unspecified</pose>\n\t\t<bndbox>\n"
        f"\t\t\t<xmin>{b[0]}</xmin>\n\t\t\t<ymin>{b[1]}</ymin>\n\t\t\t<xmax>{b[2]}</xmax>\n\t\t\t<ymax>{b[3]}</ymax>\n"
        "\t\t</bndbox>\n\t</object>\n"
        for n, b in objects
    )
    return (
        f"<annotation>\n\t<filename>{stem}.jpg</filename>\n\t<source>\n\t\t<database>DIOR</database>\n\t</source>\n"
        f"\t<size>\n\t\t<width>{SIZE}</width>\n\t\t<height>{SIZE}</height>\n\t\t<depth>3</depth>\n\t</size>\n"
        f"\t<segmented>0</segmented>\n{rows}</annotation>\n"
    )


def _class_plan(pyrng, split, groupings):
    """Class lists per image: A-only, B-only and mixed for each grouping, then fillers for coverage."""
    groups = [(g["A"], g["B"]) for g in groupings.values()]
    kinds = [side for a, b in groups for side in ((a, ()), (b, ()))]
    if split != "train":
        kinds += [(a, b) for a, b in groups]
    plans = []
    for i in range(SPLIT_SIZES[split]):
        if split != "train" and i >= SPLIT_SIZES[split] - 4:  # classes in no grouping
            plans.append([["golf course", "stadium"][i % 2], pyrng.choice(DIOR_CLASSES)])
            continue
        first, second = kinds[i % len(kinds)]
        names = [first[(i // len(kinds) + i) % 4], pyrng.choice(first)]
        plans.append(names + [second[(i // len(kinds)) % 4]] if second else names)
    return plans


def make_dior(root, groupings, seed=0):
    """Write the dataset. One extra training image is a re-encoded copy of a test image."""
    root = Path(root)
    rng, pyrng = np.random.default_rng(seed), random.Random(seed)
    xml_dir, lists = root / "Annotations" / "Horizontal Bounding Boxes", root / "ImageSets" / "Main"
    img_dirs = {"trainval": root / "JPEGImages-trainval", "test": root / "JPEGImages-test"}
    for d in (xml_dir, lists, *img_dirs.values()):
        d.mkdir(parents=True, exist_ok=True)
    number, ids = 1, {s: [] for s in SPLIT_SIZES}
    last = None
    for split in SPLIT_SIZES:
        for names in _class_plan(pyrng, split, groupings):
            stem = f"{number:05d}"
            number += 1
            img = _background(rng, SIZE, SIZE)
            objects = list(zip(names, _boxes(pyrng, len(names), SIZE, SIZE), strict=True))
            for name, box in objects:
                _draw(ImageDraw.Draw(img), DIOR_CLASSES.index(name), box)
            img.save(img_dirs["test" if split == "test" else "trainval"] / f"{stem}.jpg", quality=95)
            (xml_dir / f"{stem}.xml").write_text(_xml(stem, objects))
            ids[split].append(stem)
            last = (img, objects)
    stem = f"{number:05d}"
    last[0].save(img_dirs["trainval"] / f"{stem}.jpg", quality=70)
    (xml_dir / f"{stem}.xml").write_text(_xml(stem, last[1]))
    ids["train"].append(stem)
    for split, stems in ids.items():
        (lists / f"{split}.txt").write_text("\n".join(stems) + "\n")
    return {"near_duplicate": stem}


def make_coco(root, n=8, seed=0):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

    names = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    cats = [{"id": i, "name": n} for i, n in enumerate(names) if n not in ("__background__", "N/A")]
    root = Path(root)
    (root / "val2017").mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(exist_ok=True)
    rng, pyrng = np.random.default_rng(seed), random.Random(seed)
    images, anns = [], []
    for i in range(1, n + 1):
        w, h = [(160, 120), (120, 160)][i % 2]
        img = _background(rng, w, h)
        for box in _boxes(pyrng, 2, w, h):
            k = pyrng.randrange(len(cats))
            _draw(ImageDraw.Draw(img), k, box)
            bw, bh = box[2] - box[0], box[3] - box[1]
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cats[k]["id"], "iscrowd": 0,
                         "bbox": [box[0], box[1], bw, bh], "area": bw * bh})
        images.append({"id": i, "file_name": f"{i:012d}.jpg", "width": w, "height": h})
        img.save(root / "val2017" / f"{i:012d}.jpg", quality=95)
    (root / "annotations" / "instances_val2017.json").write_text(
        json.dumps({"images": images, "annotations": anns, "categories": cats}))


def make_synthetic(root, groupings, seed=0):
    info = make_dior(Path(root) / "DIOR", groupings, seed)
    make_coco(Path(root) / "coco", seed=seed)
    return info
