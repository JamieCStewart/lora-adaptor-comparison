"""Test-set lock. No test split is evaluated before `freeze` has written down everything that was tuned."""
import json
import os
import time
from pathlib import Path

from mergedet.config import run_name
from mergedet.data import Prepared
from mergedet.merging import adapters_hash
from mergedet.train import chosen_lr, run_dir
from mergedet.utils import log, provenance, read_json, sha, write_json


class LockedTestSet(RuntimeError):
    pass


def manifest_path(cfg, grouping, seed):
    return Path(cfg.paths.output) / "freeze" / f"{run_name(grouping, seed)}.json"


def changes_path(cfg, grouping, seed):
    return manifest_path(cfg, grouping, seed).with_suffix(".changes.jsonl")


def tuning_path(cfg, grouping, seed):
    return run_dir(cfg, grouping, seed) / "tuning.json"


def current_state(cfg, grouping, seed):
    """Everything that could influence a test result."""
    if not tuning_path(cfg, grouping, seed).exists():
        raise LockedTestSet("nothing to freeze: run `mergedet evaluate --split val` first")
    prep, tuning = Prepared(cfg), read_json(tuning_path(cfg, grouping, seed))
    splits = prep.splits["groupings"][str(grouping)]
    settings = {k: cfg[k] for k in ("synthetic", "model", "data", "lora", "train", "eval", "merge", "bootstrap", "metrics",
                                    "decision")}
    # JSON and back, so that a state read from disk compares equal.
    return json.loads(json.dumps({
        "split_hashes": {f"{split}/{kind}": sha(ids) for split, kinds in splits.items() for kind, ids in kinds.items()}
        | {"test/coco": sha(prep.splits["coco"]), "all_data": prep.hash},
        "groups": cfg.groupings[int(grouping)], "settings": settings, "cache": cfg.cache.enabled,
        "learning_rate": chosen_lr(cfg), "adapters": adapters_hash(cfg, grouping, seed),
        "tuned_merge_weight": tuning["shared_weight"], "cutoffs": tuning["cutoffs"],
    }))


def changes(cfg, grouping, seed):
    path = changes_path(cfg, grouping, seed)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def frozen_state(cfg, grouping, seed):
    """The state in force: the manifest, or the last recorded change."""
    path = manifest_path(cfg, grouping, seed)
    if not path.exists():
        raise LockedTestSet(f"test splits are locked: run `mergedet freeze` first ({path} does not exist)")
    manifest = read_json(path)
    if manifest["state_hash"] != sha(manifest["state"]):
        raise LockedTestSet(f"{path} was edited by hand")
    later = changes(cfg, grouping, seed)
    return later[-1]["state"] if later else manifest["state"]


def require_frozen(cfg, grouping, seed):
    """Raise unless the current state is the frozen one. Returns it."""
    frozen, now = frozen_state(cfg, grouping, seed), current_state(cfg, grouping, seed)
    if frozen != now:
        raise LockedTestSet(f"these differ from the freeze manifest: {sorted(_difference(frozen, now))}. "
                            "Undo the change, or run `mergedet freeze` again to record it.")
    return frozen


def _difference(old, new, where=""):
    out = {}
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out |= _difference(a, b, f"{where}{k}.")
        elif a != b:
            out[f"{where}{k}"] = [a, b]
    return out


def freeze(cfg, grouping, seed):
    """Write the manifest once. Later calls append what changed and never touch the manifest."""
    path, now = manifest_path(cfg, grouping, seed), current_state(cfg, grouping, seed)
    if not path.exists():
        write_json(path, {"state": now, "state_hash": sha(now), "provenance": provenance(cfg, seed)})
        path.chmod(0o444)
        log.info("frozen: %s", path)
        return
    difference = _difference(frozen_state(cfg, grouping, seed), now)
    if not difference:
        log.info("skip: %s is up to date", path)
        return
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "changed": difference, "state": now}
    with open(changes_path(cfg, grouping, seed), "a") as f:
        f.write(json.dumps(entry) + "\n")
        os.fsync(f.fileno())
    log.warning("recorded a change after the freeze: %s", sorted(difference))
