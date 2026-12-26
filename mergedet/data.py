"""Read DIOR and COCO, drop near-duplicates and make the fixed splits."""
import json
import random
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from mergedet.classes import canonical, unused_classes
from mergedet.config import group_names
from mergedet.utils import completed, log, provenance, read_json, sha, write_json

SPLITS = ("train", "val", "test")


# --- readers -------------------------------------------------------------------------------------
# A record is {"file", "width", "height", "objects": [[name, x1, y1, x2, y2, is_crowd], ...]}, in pixels.
def parse_voc(path):
    """(width, height, objects, number of empty boxes dropped) from one VOC XML file."""
    root = ET.parse(path).getroot()
    objects, dropped = [], 0
    for obj in root.iter("object"):
        name, box = canonical(obj.findtext("name") or ""), obj.find("bndbox")
        if box is None:
            raise ValueError(f"{path}: object without bndbox. Use DIOR's horizontal boxes, not the oriented ones.")
        x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 > x1 and y2 > y1:
            objects.append([name, x1, y1, x2, y2, 0])
        else:
            dropped += 1
    size = root.find("size")
    return int(size.findtext("width")), int(size.findtext("height")), objects, dropped


def _by_stem(paths, what):
    out = {}
    for p in paths:
        if out.setdefault(p.stem, p) != p:
            raise ValueError(f"two {what} files for {p.stem}: {out[p.stem]} and {p}")
    return out


def _find_list(root, split):
    found = sorted(root.rglob(f"{split}.txt"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one {split}.txt under {root}, found {len(found)}: {found[:3]}")
    stems = [Path(line.split()[0]).stem for line in found[0].read_text().splitlines() if line.strip()]
    if len(set(stems)) != len(stems):
        raise ValueError(f"{found[0]} lists an image twice")
    return stems


def read_dior(root):
    """Index of every image in the official lists. Folder names are free; oriented-box folders are ignored."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"DIOR folder {root} does not exist (set DIOR_ROOT)")
    images = _by_stem((p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")), "image")
    xmls = _by_stem((p for p in root.rglob("*.xml")
                     if "oriented" not in str(p.relative_to(root)).lower()), "annotation")
    index, dropped = {}, 0
    for split in SPLITS:
        stems = _find_list(root, split)
        missing = [s for s in stems if s not in images or s not in xmls]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {len(stems)} {split} images lack an image or XML file, "
                                    f"e.g. {missing[:5]}")
        for s in stems:
            if s in index:
                raise ValueError(f"image {s} is in both {index[s]['split']} and {split}")
            w, h, objects, bad = parse_voc(xmls[s])
            dropped += bad
            index[s] = {"file": str(images[s].relative_to(root)), "split": split, "width": w, "height": h,
                        "objects": objects}
    if dropped:
        log.warning("dropped %d boxes with no area", dropped)
    return index


def read_coco(annotation_file):
    data = json.loads(Path(annotation_file).read_text())
    names = {c["id"]: c["name"] for c in data["categories"]}
    index = {str(i["id"]): {"file": i["file_name"], "width": i["width"], "height": i["height"], "objects": []}
             for i in data["images"]}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        index[str(a["image_id"])]["objects"].append([names[a["category_id"]], x, y, x + w, y + h, a["iscrowd"]])
    return {"classes": [names[k] for k in sorted(names)], "images": index}


# --- near-duplicates -----------------------------------------------------------------------------
def phash(path):
    """64-bit perceptual hash: signs of the 8x8 lowest DCT frequencies about their median. Also the image size."""
    with Image.open(path) as img:
        size = img.size
        img.draft("L", (128, 128))  # fast reduced-size JPEG decoding
        pixels = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    low = dctn(pixels, norm="ortho")[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int(np.packbits(bits).view(">u8")[0]), size


def near_duplicates(hashes, train, reference, max_distance):
    """{train id: closest reference id} for training images within max_distance bits of a reference image."""
    ref = np.array([hashes[r] for r in reference], dtype=np.uint64)
    out = {}
    for t in train:
        d = np.bitwise_count(ref ^ np.uint64(hashes[t]))
        if len(d) and d.min() <= max_distance:
            out[t] = reference[int(d.argmin())]
    return out


# --- splits --------------------------------------------------------------------------------------
def kind_of(record, a_names, b_names):
    present = {o[0] for o in record["objects"]}
    has_a, has_b = bool(present & set(a_names)), bool(present & set(b_names))
    return {(True, False): "A_only", (False, True): "B_only", (True, True): "mixed"}.get((has_a, has_b))


def _pick(ids, n, key):
    """Up to n ids. Depends only on the ids and the key."""
    ids = sorted(ids)
    return sorted(random.Random(key).sample(ids, n)) if len(ids) > n else ids


def make_splits(index, duplicates, cfg):
    d = cfg.data
    pools = {g: defaultdict(list) for g in cfg.groupings}
    for g in cfg.groupings:
        a, b = group_names(cfg, g)
        unused = set(unused_classes(a, b))
        for i, rec in index.items():
            if rec["split"] == "train" and i in duplicates:
                continue
            pools[g][rec["split"], kind_of(rec, a, b)].append(i)
            if any(o[0] in unused for o in rec["objects"]):
                pools[g][rec["split"], "other"].append(i)
    available = {g: {"A": len(p["train", "A_only"]), "B": len(p["train", "B_only"]),
                     "mixed_excluded": len(p["train", "mixed"])} for g, p in pools.items()}
    n = min([d.train_per_adapter] + [v[k] for v in available.values() for k in "AB"])
    if n == 0:
        raise ValueError(f"an adapter has no training images: {available}")

    def pick(g, split, kind, limit):
        return _pick(pools[g][split, kind], limit, f"{d.split_seed}/{g}/{split}/{kind}")

    groupings = {}
    for g in cfg.groupings:
        groupings[str(g)] = {
            "train": {"A": pick(g, "train", "A_only", n), "B": pick(g, "train", "B_only", n)},
            "val": {k: pick(g, "val", k, d.val_max) for k in ("A_only", "B_only", "mixed")},
            "test": {k: pick(g, "test", k, d.test_max) for k in ("A_only", "B_only", "mixed", "other")},
        }
    return {"groupings": groupings, "train_images_per_adapter": n, "available_training": available}


def prepare(cfg):
    out = Path(cfg.paths.output) / "prepared"
    settings = {"data": cfg.data, "groupings": cfg.groupings, "synthetic": cfg.synthetic}
    if completed(out / "splits.json", settings):
        return
    started = time.time()
    log.info("reading DIOR and COCO annotations")
    index = read_dior(cfg.paths.dior)
    coco = read_coco(cfg.paths.coco_annotations)
    log.info("hashing %d images", len(index))
    root = Path(cfg.paths.dior)
    with ThreadPoolExecutor() as pool:
        hashed = dict(zip(index, pool.map(lambda r: phash(root / r["file"]), index.values()), strict=True))
    wrong = [i for i, (_, size) in hashed.items() if size != (index[i]["width"], index[i]["height"])]
    if wrong:
        raise ValueError(f"{len(wrong)} images differ in size from their XML, e.g. {wrong[:5]}")
    by_split = {s: [i for i, r in index.items() if r["split"] == s] for s in SPLITS}
    duplicates = near_duplicates({i: h for i, (h, _) in hashed.items()}, by_split["train"],
                                 by_split["val"] + by_split["test"], cfg.data.phash_max_distance)
    splits = make_splits(index, duplicates, cfg)
    splits["coco"] = _pick(coco["images"], cfg.data.coco_sample, f"{cfg.data.split_seed}/coco")
    splits["near_duplicates"] = duplicates
    write_json(out / "index.json", index)
    write_json(out / "coco.json", coco)
    write_json(out / "splits.json", splits | {"settings_hash": sha(settings), "provenance": provenance(cfg, started=started)})
    log.info("%d training images per adapter; %d near-duplicates dropped; available: %s",
             splits["train_images_per_adapter"], len(duplicates), splits["available_training"])


class Prepared:
    """What `prepare` wrote. Holds the ground truth, so metrics need neither images nor a GPU."""

    def __init__(self, cfg):
        folder = Path(cfg.paths.output) / "prepared"
        if not (folder / "splits.json").exists():
            raise FileNotFoundError(f"{folder}/splits.json is missing: run `mergedet prepare` first")
        self.cfg, self.splits = cfg, read_json(folder / "splits.json")
        self.index, self._coco = read_json(folder / "index.json"), read_json(folder / "coco.json")
        self.coco_classes = self._coco["classes"]
        # Covers image lists and labels, not timings or paths.
        self.hash = sha([self.splits["groupings"], self.splits["coco"], self.index, self._coco["images"]])

    def _records(self, ids, index, root):
        return [index[i] | {"id": i, "path": str(Path(root) / index[i]["file"])} for i in ids]

    def train(self, grouping, adapter):
        t = self.splits["groupings"][str(grouping)]["train"]
        ids = sorted(t["A"] + t["B"]) if adapter == "joint" else t[adapter]
        return self._records(ids, self.index, self.cfg.paths.dior)

    def eval_set(self, grouping, split, kind):
        """kind: A_only, B_only, mixed, other or coco."""
        if kind == "coco":
            return self.coco(self.splits["coco"])
        return self._records(self.splits["groupings"][str(grouping)][split][kind], self.index, self.cfg.paths.dior)

    def coco(self, ids=None):
        images = self._coco["images"]
        return self._records(ids if ids is not None else sorted(images, key=int), images, self.cfg.paths.coco_images)
