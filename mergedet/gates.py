"""Gates 0 to 2: checks that must hold before spending GPU time. Gate 3 lives in merging.py."""
import csv
import itertools
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from mergedet.config import group_names
from mergedet.data import Prepared, kind_of
from mergedet.utils import completed, log, provenance, sha, write_json


class GateFailed(SystemExit):
    pass


def write_gate(cfg, path, passed, settings, **details):
    write_json(path, {"passed": bool(passed), **details, "synthetic": cfg.synthetic, "settings_hash": sha(settings),
                      "provenance": provenance(cfg)})
    log.info("%s: %s", Path(path).stem, "PASS" if passed else "FAIL")


def pair_counts(records, a_names, b_names):
    """Images per (A class, B class) pair present together. One image can count for several pairs."""
    pairs = Counter()
    for r in records:
        present = {o[0] for o in r["objects"]}
        pairs.update(itertools.product([a for a in a_names if a in present], [b for b in b_names if b in present]))
    return pairs


def draw_boxes(record, path, a_names, b_names):
    img = Image.open(record["path"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    for name, x1, y1, x2, y2, _ in record["objects"]:
        color = "#ffb000" if name in a_names else "#00c8ff" if name in b_names else "#ffffff"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1 + 3, y1 + 2), name, fill=color, stroke_width=1, stroke_fill="black")
    img.save(path, quality=92)


def gate0_path(cfg):
    return Path(cfg.paths.output) / "gates" / "gate0.json"


def gate0(cfg):
    prep, g_cfg = Prepared(cfg), cfg.gates
    settings = {"data": prep.hash, "min": g_cfg.mixed_min, "share": g_cfg.pair_max_share, "n": g_cfg.label_check_images}
    if completed(gate0_path(cfg), settings):
        return
    result = {}
    for g in cfg.groupings:
        a, b = group_names(cfg, g)
        mixed = [r for r in prep.index.values() if r["split"] == "test" and kind_of(r, a, b) == "mixed"]
        pairs = pair_counts(mixed, a, b)
        top, count = pairs.most_common(1)[0] if pairs else (("-", "-"), 0)
        share = count / len(mixed) if mixed else 1.0
        result[str(g)] = {
            "passed": len(mixed) >= g_cfg.mixed_min and share <= g_cfg.pair_max_share,
            "mixed_test_images": len(mixed), "largest_pair": " + ".join(top), "largest_pair_share": round(share, 4),
            "pairs": {" + ".join(p): c for p, c in pairs.most_common()},
            "available_training": prep.splits["available_training"][str(g)],
        }
        folder = gate0_path(cfg).parent / "label_check" / f"grouping{g}"
        folder.mkdir(parents=True, exist_ok=True)
        sample = prep.eval_set(g, "test", "mixed")
        sample = sample[::max(1, len(sample) // g_cfg.label_check_images)][: g_cfg.label_check_images]
        for r in sample:
            draw_boxes(r, folder / f"{r['id']}.jpg", a, b)
        with open(folder / "label_check.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "labels_ok (y/n)", "missing_or_wrong"])
            w.writerows([r["id"], "", ""] for r in sample)
        log.info("grouping %s: %s", g, {k: v for k, v in result[str(g)].items() if k != "pairs"})
    write_gate(cfg, gate0_path(cfg), all(r["passed"] for r in result.values()), settings, groupings=result,
               train_images_per_adapter=prep.splits["train_images_per_adapter"],
               near_duplicates_dropped=len(prep.splits["near_duplicates"]))
