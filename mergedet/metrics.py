"""AP (as pycocotools computes it), the experiment's formulas, and the paired bootstrap. Needs no GPU."""
import numpy as np

IOUS = np.linspace(0.5, 0.95, 10)
RECALLS = np.linspace(0, 1, 101)
UNDEFINED = "undefined"

# Predictions are a dict of arrays, one row per kept query-class pair:
#   image (index into the record list), cls (index into the class list), score, box (xyxy pixels).


# --- matching and AP -----------------------------------------------------------------------------
def _iou(dets, gts, crowd):
    lt, rb = np.maximum(dets[:, None, :2], gts[None, :, :2]), np.minimum(dets[:, None, 2:], gts[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    area_d, area_g = np.prod(dets[:, 2:] - dets[:, :2], -1)[:, None], np.prod(gts[:, 2:] - gts[:, :2], -1)[None]
    return inter / np.maximum(np.where(crowd, area_d, area_d + area_g - inter), 1e-12)


def _match(dets, gts, crowd, thresholds):
    """Greedy COCO matching of score-sorted boxes. Returns (hit, ignored), each [threshold, detection]."""
    hit = np.zeros((len(thresholds), len(dets)), bool)
    ignored = np.zeros_like(hit)
    iou = _iou(dets, gts, crowd)
    free = np.repeat(~crowd[None], len(thresholds), 0)
    limits, rows = np.minimum(thresholds, 1 - 1e-10), np.arange(len(thresholds))
    for d in np.nonzero(iou.max(1) >= limits.min())[0]:
        candidates = np.where(free, iou[d], -1.0)
        best = candidates.shape[1] - 1 - candidates[:, ::-1].argmax(1)  # the last of equal ones, as pycocotools
        ok = candidates[rows, best] >= limits
        hit[ok, d] = True
        free[rows[ok], best[ok]] = False
        if crowd.any():  # a detection inside a crowd region counts neither way
            ignored[:, d] = ~ok & (iou[d][crowd].max() >= limits)
    return hit, ignored


class Matches:
    """One arm's predictions on one image set, matched to the ground truth once. AP is then cheap to recompute
    for any weighting of the images."""

    def __init__(self, records, classes, preds, max_dets, thresholds=IOUS):
        self.classes, self.n_images, self.per_class = list(classes), len(records), []
        gts = [[] for _ in classes]
        where = {c: i for i, c in enumerate(classes)}
        for i, r in enumerate(records):
            for name, x1, y1, x2, y2, crowd in r["objects"]:
                if name in where:
                    gts[where[name]].append((i, x1, y1, x2, y2, crowd))
        for c in range(len(classes)):
            g = np.array(gts[c], dtype=float).reshape(-1, 6)
            keep = preds["cls"] == c
            image, score, box = preds["image"][keep], preds["score"][keep], preds["box"][keep].astype(float)
            order = np.lexsort((np.arange(len(score)), -score, image))  # by image, best first, stable
            image, score, box = image[order], score[order], box[order]
            starts = np.searchsorted(image, np.arange(self.n_images + 1))
            rank_in_image = np.arange(len(image)) - starts[image] if len(image) else np.zeros(0, int)
            top = rank_in_image < max_dets
            image, score, box = image[top], score[top], box[top]
            starts = np.searchsorted(image, np.arange(self.n_images + 1))
            hit = np.zeros((len(thresholds), len(image)), bool)
            ignored = np.zeros_like(hit)
            for i in np.unique(g[:, 0]).astype(int):
                a, b = starts[i], starts[i + 1]
                if b > a:
                    gi = g[g[:, 0] == i]
                    hit[:, a:b], ignored[:, a:b] = _match(box[a:b], gi[:, 1:5], gi[:, 5] == 1, thresholds)
            order = np.argsort(-score, kind="stable")
            self.per_class.append({
                "image": image[order], "score": score[order], "hit": hit[:, order], "false": ~(hit | ignored)[:, order],
                "positives": np.bincount(g[g[:, 5] == 0, 0].astype(int), minlength=self.n_images)})

    def ap(self, weights=None):
        """AP in points, [threshold, class]; NaN for a class without objects. weights: copies of each image."""
        weights = np.ones(self.n_images) if weights is None else weights
        out = np.full((self.per_class[0]["hit"].shape[0], len(self.classes)), np.nan)
        for c, m in enumerate(self.per_class):
            positives = weights @ m["positives"]
            if positives == 0:
                continue
            w = weights[m["image"]]
            for t in range(len(out)):
                # Precision only peaks at true positives, so the curve is evaluated there. Repeated images may
                # share one position: the last copy has the highest precision and recall of the group.
                at = np.nonzero(m["hit"][t])[0]
                if len(at) == 0:
                    out[t, c] = 0
                    continue
                tp = np.cumsum(w[at])
                fp = np.cumsum(w * m["false"][t])[at]
                precision = np.maximum.accumulate((tp / np.maximum(tp + fp, 1e-12))[::-1])[::-1]
                k = np.searchsorted(tp / positives, RECALLS, side="left")
                out[t, c] = 100 * np.append(precision, 0)[np.minimum(k, len(at))].mean()
        return out

    def ap50_resampled(self, weights):
        """AP50 for each row of image weights: [resample, class]."""
        first = Matches.__new__(Matches)
        first.classes, first.n_images = self.classes, self.n_images
        first.per_class = [m | {"hit": m["hit"][:1], "false": m["false"][:1]} for m in self.per_class]
        return np.stack([first.ap(w)[0] for w in weights])

    def best_f1_cutoff(self):
        """Confidence cut-off with the best F1 at IoU 0.5 over all classes together."""
        score = np.concatenate([m["score"] for m in self.per_class])
        hit = np.concatenate([m["hit"][0] for m in self.per_class])
        false = np.concatenate([m["false"][0] for m in self.per_class])
        if not hit.any():
            return 1.0
        order = np.argsort(-score, kind="stable")
        tp, fp, score = np.cumsum(hit[order]), np.cumsum(false[order]), score[order]
        f1 = 2 * tp / (tp + fp + sum(m["positives"].sum() for m in self.per_class))
        last = np.append(score[1:] != score[:-1], True)  # a cut-off takes all equal scores or none
        return float(score[np.argmax(np.where(last, f1, -1))])

    def both_found(self, a_classes, b_classes, cutoff):
        """Share of images with at least one A and at least one B object found (IoU 0.5) above the cut-off."""
        found = {k: np.zeros(self.n_images, bool) for k in "AB"}
        for name, m in zip(self.classes, self.per_class, strict=True):
            side = "A" if name in a_classes else "B" if name in b_classes else None
            if side:
                found[side][m["image"][m["hit"][0] & (m["score"] >= cutoff)]] = True
        return float((found["A"] & found["B"]).mean())


def mean_ap(ap, classes=None, subset=None):
    """Mean over the last axis (classes), ignoring classes without objects."""
    if subset is not None:
        ap = ap[..., [classes.index(c) for c in subset]]
    present = ~np.isnan(ap)
    total = present.sum(-1)
    return np.where(total > 0, np.where(present, ap, 0).sum(-1) / np.maximum(total, 1), np.nan)[()]


# --- formulas ------------------------------------------------------------------------------------
# All work on numbers and on arrays of resamples. Undefined values are NaN inside, "undefined" in reports.
def _ratio(top, bottom, min_denominator):
    bottom = np.asarray(bottom, float)
    ok = bottom >= min_denominator
    return np.where(ok, np.asarray(top, float) / np.where(ok, bottom, 1), np.nan)[()]


def gain_kept(base, merged, routed, min_denominator=5):
    """Share of the routed gain that the merge keeps. Primary metric, AP50 on the mixed set."""
    return _ratio(np.subtract(merged, base), np.subtract(routed, base), min_denominator)


def interference(half_specialist, merged_half):
    """What adding the other specialist costs, at equal strength, on this specialist's classes."""
    return half_specialist - merged_half


def redundancy(base, other, own, min_denominator=5):
    """Share of a specialist's gain on its own classes that the other specialist achieves alone."""
    return _ratio(np.subtract(other, base), np.subtract(own, base), min_denominator)


def extra_mixed_loss(routed, merged):
    """routed, merged: {"mixed", "A_only", "B_only"}: AP50. Loss on mixed beyond the loss on single-group images."""
    gap = {k: routed[k] - merged[k] for k in ("mixed", "A_only", "B_only")}
    return gap["mixed"] - (gap["A_only"] + gap["B_only"]) / 2


def shown(x):
    return UNDEFINED if x is None or np.isnan(x) else float(x)


# --- bootstrap -----------------------------------------------------------------------------------
def resample_weights(n_images, resamples, seed):
    """How often each image is drawn: [resample, image]. Use the same array for every arm (paired)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_images, n_images), minlength=n_images) for _ in range(resamples)]).astype(float)


def interval(samples, max_undefined=0.05):
    """95% percentile interval. None if more than 5% of the resamples are undefined."""
    samples = np.asarray(samples, float)
    bad = float(np.isnan(samples).mean())
    ends = None if bad > max_undefined else [float(v) for v in np.nanpercentile(samples, [2.5, 97.5])]
    return {"interval": ends, "undefined_share": bad}


# --- decision ------------------------------------------------------------------------------------
def decide(kept, coco_loss, rules):
    """kept: {grouping: gain kept, "undefined" or None if not run}; coco_loss: {grouping: AP points or None}."""
    if any(v is None for v in [*kept.values(), *coco_loss.values()]):
        return "incomplete", "not all groupings have been run"
    if UNDEFINED in kept.values():
        return UNDEFINED, "gain kept is undefined for a grouping: the specialists gained under the minimum"
    # Rounded so that three times 0.7 averages 0.7.
    mean, low, worst = round(float(np.mean(list(kept.values()))), 9), min(kept.values()), max(coco_loss.values())
    facts = f"mean gain kept {100 * mean:.1f}%, lowest {100 * low:.1f}%, largest COCO loss {worst:.2f} AP"
    if mean < rules.not_supported_mean:
        return "not supported", facts
    if mean >= rules.supported_mean and low >= rules.supported_min and worst <= rules.coco_loss_max:
        return "supported", facts
    return "conditional", facts
