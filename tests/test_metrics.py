import contextlib
import io

import numpy as np
import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from mergedet.config import Cfg
from mergedet.metrics import (
    Matches,
    decide,
    extra_mixed_loss,
    gain_kept,
    interference,
    interval,
    mean_ap,
    redundancy,
    resample_weights,
    shown,
)

CLASSES = ["a", "b", "c", "d"]


def random_case(seed, n_images=30, crowd=True):
    """Ground truth of classes a to c (d has none), and predictions made by shaking it and adding noise."""
    rng = np.random.default_rng(seed)
    records, rows = [], []
    for i in range(n_images):
        objects = []
        for _ in range(rng.integers(0, 7)):
            x, y, w, h = rng.uniform(0, 60), rng.uniform(0, 60), rng.uniform(5, 40), rng.uniform(5, 40)
            c = int(rng.integers(0, 3))
            objects.append([CLASSES[c], x, y, x + w, y + h, int(crowd and rng.random() < 0.1)])
            for _ in range(rng.integers(0, 4)):
                box = np.array([x, y, x + w, y + h]) + rng.normal(0, 3, 4)
                box[2:] = np.maximum(box[2:], box[:2] + 1)
                rows.append((i, int(rng.integers(0, 4)) if rng.random() < 0.2 else c, round(rng.random(), 2), *box))
        records.append({"id": str(i), "objects": objects})
    r = np.array(rows)
    return records, {"image": r[:, 0].astype(int), "cls": r[:, 1].astype(int), "score": r[:, 2], "box": r[:, 3:]}


def pycoco(records, preds, max_dets, copies=None):
    copies = np.ones(len(records), int) if copies is None else copies.astype(int)
    images, anns, dets, new = [], [], [], 0
    for i, r in enumerate(records):
        mine = np.nonzero(preds["image"] == i)[0]
        for _ in range(copies[i]):
            new += 1
            images.append({"id": new})
            for name, x1, y1, x2, y2, crowd in r["objects"]:
                anns.append({"id": len(anns) + 1, "image_id": new, "category_id": CLASSES.index(name) + 1,
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": crowd})
            for k in mine:
                x1, y1, x2, y2 = preds["box"][k]
                dets.append({"image_id": new, "category_id": int(preds["cls"][k]) + 1, "score": float(preds["score"][k]),
                             "bbox": [x1, y1, x2 - x1, y2 - y1]})
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.maxDets = [max_dets]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, 0]  # [iou, recall, class]
    return np.where((p == -1).all(1), np.nan, 100 * p.mean(1))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("max_dets", [2, 100])
def test_ap_matches_pycocotools(seed, max_dets):
    records, preds = random_case(seed)
    ours, theirs = Matches(records, CLASSES, preds, max_dets).ap(), pycoco(records, preds, max_dets)
    np.testing.assert_allclose(ours, theirs, atol=1e-9)
    assert np.isnan(ours[:, 3]).all() and 0 < mean_ap(ours[0]) < 100


def test_resampled_ap_matches_pycocotools_on_repeated_images():
    records, preds = random_case(1)
    preds["score"] = np.random.default_rng(0).permutation(len(preds["score"])) / len(preds["score"])  # no ties
    weights = resample_weights(len(records), 5, seed=0)
    ours = Matches(records, CLASSES, preds, 100).ap50_resampled(weights)
    for w, row in zip(weights, ours, strict=True):
        assert w.sum() == len(records)
        np.testing.assert_allclose(row, pycoco(records, preds, 100, w)[0], atol=1e-9)


def test_perfect_is_100_and_empty_is_0():
    records, _ = random_case(3, crowd=False)
    rows = [(i, CLASSES.index(o[0]), 0.9, *o[1:5]) for i, r in enumerate(records) for o in r["objects"]]
    r = np.array(rows)
    perfect = {"image": r[:, 0].astype(int), "cls": r[:, 1].astype(int), "score": r[:, 2], "box": r[:, 3:]}
    ap = Matches(records, CLASSES, perfect, 300).ap()
    assert mean_ap(ap[0]) == pytest.approx(100) and mean_ap(ap.mean(0)) == pytest.approx(100)
    empty = {k: v[:0] for k, v in perfect.items()}
    assert mean_ap(Matches(records, CLASSES, empty, 300).ap()[0]) == 0


def test_mean_ap_skips_absent_classes_and_takes_subsets():
    ap = np.array([40.0, np.nan, 60.0, 20.0])
    assert mean_ap(ap) == 40 and mean_ap(ap, CLASSES, ["a", "b"]) == 40 and mean_ap(ap, CLASSES, ["c", "d"]) == 40
    assert np.isnan(mean_ap(ap, CLASSES, ["b"]))


# --- formulas, worked by hand
def test_gain_kept():
    # Routed gains 30 over base, the merge gains 24: it keeps 24/30 = 80%.
    assert gain_kept(20, 44, 50) == pytest.approx(0.8)
    assert gain_kept(20, 15, 50) == pytest.approx(-5 / 30)
    assert shown(gain_kept(20, 24, 24.9)) == "undefined"  # the gain is 4.9, under 5
    assert shown(gain_kept(20, 25, 25)) == 1.0  # exactly 5 is enough
    assert shown(gain_kept(20, 10, 15)) == "undefined"  # the specialists made things worse
    np.testing.assert_allclose(gain_kept(np.array([20, 20]), np.array([44, 22]), np.array([50, 21])), [0.8, np.nan])


def test_interference():
    assert interference(45, 41.5) == 3.5  # A at half strength scores 45 on A classes, the merge 41.5


def test_redundancy():
    # On B classes: base 10, B alone 40 (gain 30), A alone 22 (gain 12): A achieves 40% of B's gain.
    assert redundancy(base=10, other=22, own=40) == pytest.approx(0.4)
    assert shown(redundancy(10, 12, 13)) == "undefined"


def test_extra_mixed_loss():
    # Gaps: mixed 50-40 = 10, A-only 60-56 = 4, B-only 70-68 = 2. Extra = 10 - 3 = 7.
    assert extra_mixed_loss({"mixed": 50, "A_only": 60, "B_only": 70}, {"mixed": 40, "A_only": 56, "B_only": 68}) == 7


def tiny_case():
    """Image 0 has a and b; image 1 has a and b; image 2 has a only."""
    box = [0, 0, 10, 10]
    records = [{"objects": [["a", *box, 0], ["b", 20, 20, 30, 30, 0]]}, {"objects": [["a", *box, 0], ["b", 20, 20, 30, 30, 0]]},
               {"objects": [["a", *box, 0]]}]
    rows = [(0, 0, 0.9, *box), (0, 1, 0.8, 20, 20, 30, 30),  # both found
            (1, 0, 0.7, *box), (1, 1, 0.3, 20, 20, 30, 30),  # b found with low confidence
            (2, 0, 0.6, 50, 50, 60, 60)]  # wrong place
    r = np.array(rows, float)
    return records, {"image": r[:, 0].astype(int), "cls": r[:, 1].astype(int), "score": r[:, 2], "box": r[:, 3:]}


def test_both_found_rate():
    m = Matches(*[tiny_case()[0], ["a", "b"], tiny_case()[1]], 300)
    assert m.both_found(["a"], ["b"], 0.5) == pytest.approx(1 / 3)
    assert m.both_found(["a"], ["b"], 0.3) == pytest.approx(2 / 3)
    assert m.both_found(["a"], ["b"], 0.85) == 0


def test_f1_cutoff():
    # 5 objects. F1 = 2TP/(kept+5): keep 1: 2/6, 2: 4/7, 3: 6/8, 4 (adds the wrong one): 6/9, 5: 8/10 = best.
    records, preds = tiny_case()
    assert Matches(records, ["a", "b"], preds, 300).best_f1_cutoff() == pytest.approx(0.3)
    preds["box"][3] += 40  # now the last one is wrong too, so the best is to keep three
    assert Matches(records, ["a", "b"], preds, 300).best_f1_cutoff() == pytest.approx(0.7)


def test_resamples_are_paired_and_seeded():
    a, b = resample_weights(10, 4, 0), resample_weights(10, 4, 0)
    assert np.array_equal(a, b) and not np.array_equal(a, resample_weights(10, 4, 1)) and (a.sum(1) == 10).all()


def test_interval():
    r = interval(np.arange(101.0))
    assert r == {"interval": [2.5, 97.5], "undefined_share": 0}
    assert interval([1, 2, np.nan])["interval"] is None


RULES = Cfg(supported_mean=0.9, supported_min=0.8, coco_loss_max=2.0, not_supported_mean=0.7)


@pytest.mark.parametrize("kept,coco,want", [
    ((0.95, 0.92, 0.85), (1, 2, 0), "supported"),
    ((0.99, 0.99, 0.79), (0, 0, 0), "conditional"),  # one grouping under 80%
    ((0.95, 0.95, 0.95), (0, 2.1, 0), "conditional"),  # COCO loss over 2
    ((0.85, 0.85, 0.85), (0, 0, 0), "conditional"),
    ((0.7, 0.7, 0.7), (0, 0, 0), "conditional"),
    ((0.9, 0.6, 0.5), (0, 0, 0), "not supported"),
    ((0.9, "undefined", 0.9), (0, 0, 0), "undefined"),
    ((0.9, None, 0.9), (0, None, 0), "incomplete"),
])
def test_decision(kept, coco, want):
    assert decide(dict(zip("123", kept, strict=True)), dict(zip("123", coco, strict=True)), RULES)[0] == want
