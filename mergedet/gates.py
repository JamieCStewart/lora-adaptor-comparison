"""Gates 0 to 2: checks that must hold before spending GPU time. Gate 3 lives in merging.py."""
import csv
import itertools
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from mergedet.cache import Runner
from mergedet.config import group_names
from mergedet.data import Prepared, kind_of
from mergedet.metrics import Matches, mean_ap
from mergedet.model import Prompt, load_model
from mergedet.utils import completed, device, log, on_main, provenance, read_json, sha, write_json


class GateFailed(SystemExit):
    pass


def write_gate(cfg, path, passed, settings, **details):
    write_json(path, {"passed": bool(passed), **details, "synthetic": cfg.synthetic, "settings_hash": sha(settings),
                      "provenance": provenance(cfg)})
    log.info("%s: %s", Path(path).stem, "PASS" if passed else "FAIL")


def gate_done(path, settings):
    """Like `completed`, but a failed gate may be tried again with other settings."""
    path = Path(path)
    if path.exists() and not read_json(path)["passed"] and read_json(path)["settings_hash"] != sha(settings):
        log.info("%s failed with other settings before; running it again", path.stem)
        return False
    return completed(path, settings)


def enforce(cfg, path, grouping=None):
    """Stop if a gate failed, unless gates.enforce is false. For gate0, only the given grouping counts."""
    result = read_json(path)
    passed = result["groupings"][str(grouping)]["passed"] if grouping is not None else result["passed"]
    if passed:
        return
    text = f"{path.stem} FAILED{'' if grouping is None else f' for grouping {grouping}'}: see {path}"
    if cfg.gates.enforce:
        raise GateFailed(text + ". To continue anyway, add --set gates.enforce=false")
    log.warning("%s (not enforced)", text)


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
    if gate_done(gate0_path(cfg), settings):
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


# --- gate 1 --------------------------------------------------------------------------------------
def gate_path(cfg, name):
    return Path(cfg.paths.output) / "gates" / f"{name}.json"


def _coco_base_ap(cfg, prep):
    from mergedet.evaluate import predict

    path = gate_path(cfg, "coco_base")
    settings = {"data": prep.hash, "model": cfg.model, "top_k": cfg.eval.top_k, "max_dets": cfg.eval.coco_max_dets}
    if not completed(path, settings):
        model, tokenizer, processor = load_model(cfg)
        model.to(device())
        records = prep.coco()
        runner = Runner(cfg, model, processor, use_cache=False)  # 5,000 images read once are not worth caching
        preds = predict(cfg, model, runner, records, Prompt(prep.coco_classes, tokenizer), kind="coco")

        def finish():
            ap = Matches(records, prep.coco_classes, preds, cfg.eval.coco_max_dets).ap()
            write_json(path, {"ap": float(mean_ap(ap.mean(0))), "ap50": float(mean_ap(ap[0])), "images": len(records),
                              "synthetic": cfg.synthetic, "settings_hash": sha(settings), "provenance": provenance(cfg)})

        on_main(finish)
    return read_json(path)


def gate1(cfg):
    """Base AP on all of COCO val2017, then training speed and memory with and without the cache."""
    from mergedet.train import train_adapter

    prep, g, path = Prepared(cfg), cfg.gates, gate_path(cfg, "gate1")
    checkpointing = cfg.train.gradient_checkpointing
    settings = {"data": prep.hash, "model": cfg.model, "top_k": cfg.eval.top_k, "max_dets": cfg.eval.coco_max_dets,
                "expect": [g.coco_ap, g.coco_ap_tolerance, g.memory_limit_gb], "steps": g.timing_steps,
                "checkpointing": checkpointing}
    if gate_done(path, settings):
        return
    base = _coco_base_ap(cfg, prep)  # saved on its own, so that running out of memory below does not lose it
    timing = {}
    for name, cached in (("without_cache", False), ("with_cache", True)):
        folder = path.parent / f"timing_{name}{'_checkpointing' if checkpointing else ''}"
        train_adapter(cfg, folder, cfg.pilot.grouping, "A", 0, cfg.pilot.learning_rates[0], g.timing_steps,
                      use_cache=cached, prefill=cached)
        r = read_json(folder / "result.json")
        timing[name] = {k: r[k] for k in ("median_step_seconds", "peak_gpu_memory_gb", "prefill_seconds")}

    def finish():
        value = base["ap"]
        peak = [t["peak_gpu_memory_gb"] for t in timing.values() if t["peak_gpu_memory_gb"] is not None]
        ap_ok, memory_ok = abs(value - g.coco_ap) <= g.coco_ap_tolerance, max(peak, default=0) <= g.memory_limit_gb
        write_gate(cfg, path, ap_ok and memory_ok, settings, coco_ap=value, coco_ap50=base["ap50"],
                   coco_images=base["images"], expected_ap=g.coco_ap, ap_passed=ap_ok, memory_passed=memory_ok, timing=timing,
                   hint=None if memory_ok else "set train.gradient_checkpointing=true")

    on_main(finish)


# --- pilot, gate 2 and length check --------------------------------------------------------------
def _val_ap50(cfg, paths):
    """AP50 of adapters (and the base model) on the A-only val images of the pilot grouping, with A's names."""
    from mergedet.evaluate import predict
    from mergedet.merging import Arms

    grouping = cfg.pilot.grouping
    names = group_names(cfg, grouping)[0]
    arms, records = Arms(cfg, paths), Prepared(cfg).eval_set(grouping, "val", "A_only")
    out = {}
    for state in ("base", *paths):
        with arms.active(state) as net:
            preds = predict(cfg, net, arms.runner, records, Prompt(names, arms.tokenizer))
        out[state] = float(mean_ap(Matches(records, names, preds, cfg.eval.max_dets).ap()[0]))
    return out


def pilot(cfg):
    """Train adapter A of the pilot grouping at each learning rate, pick the best on val, check gate 2."""
    from mergedet.train import pilot_path, train_adapter, train_settings

    p, folder = cfg.pilot, pilot_path(cfg).parent
    settings = {"data": Prepared(cfg).hash, "pilot": p, "train": train_settings(cfg), "model": cfg.model, "lora": cfg.lora,
                "min_gain": cfg.gates.pilot_min_gain, "cache": cfg.cache.enabled}
    if gate_done(gate_path(cfg, "gate2"), settings) and completed(pilot_path(cfg), settings):
        return
    paths = {}
    for lr in p.learning_rates:
        train_adapter(cfg, folder / f"lr_{lr:g}", p.grouping, "A", 0, lr, p.steps)
        paths[f"lr_{lr:g}"] = folder / f"lr_{lr:g}" / "final"
    ap50 = _val_ap50(cfg, paths)
    best = max(p.learning_rates, key=lambda lr: ap50[f"lr_{lr:g}"])
    gain = ap50[f"lr_{best:g}"] - ap50["base"]

    def finish():
        write_json(pilot_path(cfg), {"best_lr": best, "val_ap50": ap50, "synthetic": cfg.synthetic,
                                     "settings_hash": sha(settings), "provenance": provenance(cfg, 0)})
        write_gate(cfg, gate_path(cfg, "gate2"), gain >= cfg.gates.pilot_min_gain, settings, best_lr=best, gain_ap50=gain,
                   required=cfg.gates.pilot_min_gain, val_ap50=ap50)

    on_main(finish)


def length_check(cfg):
    """Does the first adapter still improve over its last steps? A flag, not a gate."""
    from mergedet.train import run_dir

    path, t = gate_path(cfg, "length_check"), cfg.train
    folder = run_dir(cfg, cfg.pilot.grouping, 0) / "A"
    before = f"step{t.steps - t.length_check_steps}"
    settings = {"adapter": read_json(folder / "result.json")["settings_hash"], "rise": t.length_check_rise, "from": before}
    if completed(path, settings):
        return
    ap50 = _val_ap50(cfg, {"before": folder / before, "last": folder / "final"})
    rise = ap50["last"] - ap50["before"]

    def finish():
        write_json(path, {"flag": rise > t.length_check_rise, "rise_ap50": rise, "over_last_steps": t.length_check_steps,
                          "val_ap50": ap50, "settings_hash": sha(settings), "provenance": provenance(cfg, 0)})
        if rise > t.length_check_rise:
            log.warning("LENGTH CHECK: val AP50 still rose by %.1f points over the last %d steps", rise, t.length_check_steps)

    on_main(finish)
