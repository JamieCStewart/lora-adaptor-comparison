"""Raw predictions of every weight state, tuning on val, latency."""
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist

from mergedet.cache import Runner, prefetch
from mergedet.classes import unused_classes
from mergedet.config import group_names
from mergedet.data import Prepared
from mergedet.lock import require_frozen, tuning_path
from mergedet.merging import Arms, adapter_paths, adapters_hash, merge_name
from mergedet.metrics import Matches, mean_ap
from mergedet.model import Prompt, decode
from mergedet.train import run_dir
from mergedet.utils import barrier, completed, device, log, on_main, provenance, rank, sha, world, write_json

PRIMARY = "merge_0.5"
CORE_STATES = ("base", "A", "B", "joint", PRIMARY, "merge_1", "A_half", "B_half")
CORE_ARMS = ("base", "A", "B", "routed", "joint", PRIMARY, "merge_1", "A_half", "B_half")


# --- one pass over a set of images ---------------------------------------------------------------
def predict(cfg, net, runner, records, prompt, groups=None, kind="dior"):
    """Prediction arrays for `net` as it is now. Processes share the images; each gets the full result."""
    size = 1 if kind == "coco" else cfg.eval.batch_size
    mine = list(range(len(records)))[rank()::world()]
    batches = [mine[i:i + size] for i in range(0, len(mine), size)]
    image, cls, score, box = [], [], [], []
    for ids, items in prefetch(lambda b: (b, [runner.load(records[i], kind) for i in b]), batches):
        with torch.no_grad():
            out = runner.forward(net, items, prompt)
        sizes = [(records[i]["width"], records[i]["height"]) for i in ids]
        for i, (c, s, b) in zip(ids, decode(out, prompt, sizes, cfg.eval.top_k, groups), strict=True):
            image.append(np.full(len(c), i, np.int32))
            cls.append(c.astype(np.int16))
            score.append(s.astype(np.float32))
            box.append(b.astype(np.float32))
    parts = {"image": image, "cls": cls, "score": score, "box": box}
    part = {k: np.concatenate(v) if v else np.zeros((0, 4) if k == "box" else 0, np.float32) for k, v in parts.items()}
    if world() > 1:
        everyone = [None] * world()
        dist.all_gather_object(everyone, part)
        part = {k: np.concatenate([p[k] for p in everyone]) for k in part}
    order = np.argsort(part["image"], kind="stable")
    return {k: v[order] for k, v in part.items()} | {"image": part["image"][order].astype(np.int32)}


# --- which passes to run -------------------------------------------------------------------------
def pass_classes(cfg, grouping, name, coco_classes=()):
    """(class names in the prompt, groups that each keep their own top pairs)."""
    a, b = group_names(cfg, grouping)
    return {"eight": (a + b, [range(4), range(4, 8)]), "fourA": (a, None), "fourB": (b, None),
            "other": (unused_classes(a, b), None), "coco": (list(coco_classes), None)}[name]


def plan(cfg, split, tuned_weight=None):
    """{state: [(image set, pass)]}. Only passes that some metric reads."""
    if split == "val":
        jobs = {s: [("mixed", "eight")] for s in CORE_STATES}
        for w in cfg.merge.shared_weights:
            jobs[merge_name(w)] = [("mixed", "eight")]
        jobs["A"], jobs["B"] = jobs["A"] + [("mixed", "fourA")], jobs["B"] + [("mixed", "fourB")]
        return jobs
    core = [("A_only", "eight"), ("A_only", "fourA"), ("B_only", "eight"), ("B_only", "fourB"),
            ("mixed", "eight"), ("mixed", "fourA"), ("mixed", "fourB"), ("other", "other"), ("coco", "coco")]
    jobs = {s: list(core) for s in CORE_STATES}
    for s in exploratory_states(cfg, tuned_weight):
        jobs.setdefault(s, [("mixed", "eight")])
    return jobs


def exploratory_states(cfg, tuned_weight):
    return [merge_name(tuned_weight), "linear", "ties", *(f"dare_{i}" for i in range(cfg.merge.dare_draws))]


def pred_path(cfg, grouping, seed, split, kind, state, name):
    return run_dir(cfg, grouping, seed) / "predictions" / split / kind / f"{state}__{name}.npz"


def evaluate(cfg, grouping, seed, split):
    """Write raw predictions for every pass of a split. Test splits need the freeze manifest."""
    if split not in ("val", "test"):
        raise ValueError(split)
    tuned = require_frozen(cfg, grouping, seed)["tuned_merge_weight"] if split == "test" else None
    prep, arms = Prepared(cfg), None
    common = {"data": prep.hash, "model": cfg.model, "adapters": adapters_hash(cfg, grouping, seed), "top_k": cfg.eval.top_k,
              "cache": cfg.cache.enabled, "synthetic": cfg.synthetic}
    for state, jobs in plan(cfg, split, tuned).items():
        todo = []
        for kind, name in jobs:
            path = pred_path(cfg, grouping, seed, split, kind, state, name)
            dense = {"ties": cfg.merge.ties_density} if state == "ties" else {"dare": cfg.merge.dare_drop} if "dare" in state else {}
            settings = common | dense | {"split": split, "kind": kind, "state": state, "pass": name}
            if not completed(path.with_suffix(".json"), settings):
                todo.append((kind, name, path, settings))
        if not todo:
            continue
        arms = arms or Arms(cfg, adapter_paths(cfg, grouping, seed), seed)
        with arms.active(state) as net:
            for kind, name, path, settings in todo:
                started = time.time()
                records = prep.eval_set(grouping, split, kind)
                classes, groups = pass_classes(cfg, grouping, name, prep.coco_classes)
                preds = predict(cfg, net, arms.runner, records, Prompt(classes, arms.tokenizer), groups, kind)
                if rank() == 0:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, **preds)
                    write_json(path.with_suffix(".json"), {
                        "settings": settings, "settings_hash": sha(settings), "classes": classes,
                        "image_ids": [r["id"] for r in records], "provenance": provenance(cfg, seed, started)})
                barrier()
                log.info("%s %s %s %s: %d images, %.0f s", split, kind, state, name, len(records), time.time() - started)
    if split == "val":
        on_main(tune, cfg, grouping, seed)
    else:
        if rank() == 0:
            latency(cfg, grouping, seed, arms)
        barrier()


# --- reading predictions back --------------------------------------------------------------------
def top_per_image(preds, k):
    order = np.lexsort((np.arange(len(preds["score"])), -preds["score"], preds["image"]))
    image = preds["image"][order]
    keep = order[np.arange(len(image)) - np.searchsorted(image, image) < k]
    return {n: v[keep] for n, v in preds.items()}


def load_arm(cfg, grouping, seed, split, kind, arm, prompt):
    """An arm's predictions over the eight classes (or the classes of `other` and `coco`).

    prompt: "eight" (one prompt), "four" (A and B names in separate passes), or None for other and coco.
    """
    def read(state, name):
        with np.load(pred_path(cfg, grouping, seed, split, kind, state, name)) as z:
            return {k: z[k] for k in z.files}

    if prompt is None:
        return read("base" if arm == "routed" else arm, kind)  # routed switches the adapters off here
    parts = []
    for side, first in (("A", 0), ("B", 4)):
        state = side if arm == "routed" else arm
        if prompt == "eight":
            p = read(state, "eight")
            p = {k: v[(p["cls"] >= first) & (p["cls"] < first + 4)] for k, v in p.items()}
        elif kind in ("A_only", "B_only") and kind[0] != side:
            continue  # nothing to find there, so the pass was not run
        else:
            p = read(state, f"four{side}")
            p["cls"] = p["cls"] + first
        parts.append(p)
    return top_per_image({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, cfg.eval.top_k)


def headline_prompt(arm):
    return "four" if arm == "routed" else "eight"


def match_arm(cfg, prep, grouping, seed, split, kind, arm, prompt):
    classes = pass_classes(cfg, grouping, "eight" if prompt else kind, prep.coco_classes)[0]
    limit = cfg.eval.coco_max_dets if kind == "coco" else cfg.eval.max_dets
    return Matches(prep.eval_set(grouping, split, kind), classes, load_arm(cfg, grouping, seed, split, kind, arm, prompt), limit)


# --- tuning on val -------------------------------------------------------------------------------
def tune(cfg, grouping, seed):
    """Choose the shared merge weight and each arm's confidence cut-off on the mixed val images."""
    path, prep = tuning_path(cfg, grouping, seed), Prepared(cfg)
    settings = {"adapters": adapters_hash(cfg, grouping, seed), "data": prep.hash, "merge": cfg.merge,
                "top_k": cfg.eval.top_k, "max_dets": cfg.eval.max_dets}
    if completed(path, settings):
        return

    def matches(arm):
        return match_arm(cfg, prep, grouping, seed, "val", "mixed", arm, headline_prompt(arm))

    scores = {w: float(mean_ap(matches(merge_name(w)).ap()[0])) for w in cfg.merge.shared_weights}
    best = max(scores, key=scores.get)  # the smaller weight on a tie
    write_json(path, {"shared_weight": best, "val_ap50_by_weight": {str(w): s for w, s in scores.items()},
                      "cutoffs": {arm: matches(arm).best_f1_cutoff() for arm in CORE_ARMS},
                      "settings_hash": sha(settings), "provenance": provenance(cfg, seed)})
    log.info("shared merge weight %s, val AP50 %s", best, scores)


# --- latency -------------------------------------------------------------------------------------
def latency(cfg, grouping, seed, arms=None):
    """Time per image, one image at a time, without the cache and without reading the file. Uses val images."""
    path = run_dir(cfg, grouping, seed) / "latency.json"
    settings = {"adapters": adapters_hash(cfg, grouping, seed), "images": cfg.eval.latency_images, "model": cfg.model}
    if completed(path, settings):
        return
    arms = arms or Arms(cfg, adapter_paths(cfg, grouping, seed), seed)
    runner = Runner(cfg, arms.model, arms.processor, use_cache=False)
    records = Prepared(cfg).eval_set(grouping, "val", "mixed")[: cfg.eval.latency_images]
    items = [runner.load(r) for r in records]
    a, b = group_names(cfg, grouping)
    eight = Prompt(a + b, arms.tokenizer)
    passes = {arm: [(arm, eight)] for arm in ("base", "joint", PRIMARY)}
    passes["routed"] = [("A", Prompt(a, arms.tokenizer)), ("B", Prompt(b, arms.tokenizer))]
    cuda, result = device().type == "cuda", {}
    for arm, steps in passes.items():
        times = []
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for item in [items[0]] * 3 + items:  # three warm-up images
            begin = time.perf_counter()
            for state, prompt in steps:
                with arms.active(state) as net, torch.no_grad():
                    runner.forward(net, [dict(item)], prompt).logits.sum().item()  # waits for the GPU
            times.append(time.perf_counter() - begin)
        result[arm] = {"median_ms": 1000 * statistics.median(times[3:]), "passes": len(steps),
                       "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None}
    write_json(path, {"arms": result, "settings_hash": sha(settings), "provenance": provenance(cfg, seed)})
