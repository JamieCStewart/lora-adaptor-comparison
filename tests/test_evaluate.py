"""Prediction files, the test-set lock, and the report's arithmetic on planted predictions."""
import copy
import shutil

import numpy as np
import pytest

from mergedet.config import group_names
from mergedet.data import Prepared
from mergedet.evaluate import (
    PRIMARY,
    evaluate,
    load_arm,
    pass_classes,
    plan,
    pred_path,
    top_per_image,
)
from mergedet.lock import (
    LockedTestSet,
    changes,
    freeze,
    frozen_state,
    manifest_path,
    require_frozen,
    tuning_path,
)
from mergedet.metrics import UNDEFINED
from mergedet.report import report, run_metrics
from mergedet.train import pilot_path, run_dir
from mergedet.utils import StaleOutput, read_json, write_json


@pytest.fixture
def cfg(trained, tmp_path):
    """A private copy of the trained run, with the pilot's choice in place."""
    shutil.copytree(trained.paths.output, tmp_path / "out")
    cfg = copy.deepcopy(trained)
    cfg["paths"]["output"] = str(tmp_path / "out")
    write_json(pilot_path(cfg), {"best_lr": 1e-2})
    return cfg


@pytest.fixture(scope="session")
def tuned_copy(trained, tmp_path_factory):
    out = tmp_path_factory.mktemp("tuned") / "out"
    shutil.copytree(trained.paths.output, out)
    cfg = copy.deepcopy(trained)
    cfg["paths"]["output"] = str(out)
    write_json(pilot_path(cfg), {"best_lr": 1e-2})
    evaluate(cfg, 1, 0, "val")
    return cfg


@pytest.fixture
def tuned(tuned_copy, tmp_path):
    """After evaluation on val, before the freeze."""
    shutil.copytree(tuned_copy.paths.output, tmp_path / "out")
    cfg = copy.deepcopy(tuned_copy)
    cfg["paths"]["output"] = str(tmp_path / "out")
    return cfg


# --- the lock
def test_test_split_is_locked_before_freeze(cfg):
    with pytest.raises(LockedTestSet, match="mergedet freeze"):
        evaluate(cfg, 1, 0, "test")
    with pytest.raises(LockedTestSet, match="--split val"):
        freeze(cfg, 1, 0)
    assert not (run_dir(cfg, 1, 0) / "predictions/test").exists()


def test_val_does_not_unlock_test_but_freeze_does(tuned):
    with pytest.raises(LockedTestSet):
        evaluate(tuned, 1, 0, "test")
    freeze(tuned, 1, 0)
    state = require_frozen(tuned, 1, 0)
    assert {"split_hashes", "settings", "tuned_merge_weight", "cutoffs", "learning_rate", "adapters"} <= state.keys()
    assert {"test/A_only", "test/B_only", "test/mixed", "test/other", "test/coco"} <= state["split_hashes"].keys()
    assert state["settings"]["metrics"]["min_denominator"] == 5 and "routed" in state["cutoffs"]


def test_changes_are_recorded_and_the_manifest_is_kept(tuned):
    freeze(tuned, 1, 0)
    before = manifest_path(tuned, 1, 0).read_bytes()
    tuned["eval"]["top_k"] = 100
    with pytest.raises(LockedTestSet, match="settings.eval.top_k"):
        evaluate(tuned, 1, 0, "test")
    freeze(tuned, 1, 0)
    freeze(tuned, 1, 0)  # nothing new to record
    assert manifest_path(tuned, 1, 0).read_bytes() == before
    assert [c["changed"] for c in changes(tuned, 1, 0)] == [{"settings.eval.top_k": [300, 100]}]
    assert require_frozen(tuned, 1, 0)["settings"]["eval"]["top_k"] == 100


def test_changed_split_or_cutoff_or_adapter_locks_again(tuned):
    freeze(tuned, 1, 0)
    for path, edit in (
        (tuning_path(tuned, 1, 0), lambda d: d["cutoffs"].update(base=0.123)),
        ("splits", lambda d: d["groupings"]["1"]["test"]["mixed"].pop()),
    ):
        path = f"{tuned.paths.output}/prepared/splits.json" if path == "splits" else path
        good = read_json(path)
        bad = copy.deepcopy(good)
        edit(bad)
        write_json(path, bad)
        with pytest.raises(LockedTestSet, match="differ"):
            require_frozen(tuned, 1, 0)
        write_json(path, good)
    require_frozen(tuned, 1, 0)
    weights = run_dir(tuned, 1, 0) / "A/final/adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes() + b" ")
    with pytest.raises(LockedTestSet, match="adapters.A"):
        require_frozen(tuned, 1, 0)


def test_hand_edited_manifest_is_refused(tuned):
    freeze(tuned, 1, 0)
    path = manifest_path(tuned, 1, 0)
    m = read_json(path)
    m["state"]["tuned_merge_weight"] = 0.123
    write_json(path, m)
    with pytest.raises(LockedTestSet, match="edited"):
        frozen_state(tuned, 1, 0)


# --- predictions
def test_plan_covers_the_spec(trained):
    p = plan(trained, "test", 0.7)
    assert set(p) == {"base", "A", "B", "joint", "merge_0.5", "merge_1", "A_half", "B_half", "merge_0.7", "linear", "ties",
                      "dare_0", "dare_1", "dare_2"}
    assert {k for k, _ in p["base"]} == {"A_only", "B_only", "mixed", "other", "coco"}
    assert p["ties"] == p["dare_2"] == p["merge_0.7"] == [("mixed", "eight")]
    assert len(plan(trained, "test", 0.5)["merge_0.5"]) == 9  # a tuned weight equal to a core merge changes nothing
    assert all(kind == "mixed" for jobs in plan(trained, "val").values() for kind, _ in jobs)


def test_val_predictions_and_skipping(tuned):
    path = pred_path(tuned, 1, 0, "val", "mixed", "A", "eight")
    with np.load(path) as z:
        n_images = len(Prepared(tuned).eval_set(1, "val", "mixed"))
        assert set(z.files) == {"image", "cls", "score", "box"} and set(z["image"]) == set(range(n_images))
        # Up to 300 pairs per group; the tiny model has 40 queries x 4 classes in each.
        assert (np.bincount(z["image"]) == 320).all() and set(z["cls"]) == set(range(8))
    stamp = path.stat().st_mtime_ns
    evaluate(tuned, 1, 0, "val")
    assert path.stat().st_mtime_ns == stamp
    tuned["eval"]["top_k"] = 10
    with pytest.raises(StaleOutput):
        evaluate(tuned, 1, 0, "val")


def test_routed_takes_each_group_from_its_specialist(tuned):
    routed = load_arm(tuned, 1, 0, "val", "mixed", "routed", "four")
    with np.load(pred_path(tuned, 1, 0, "val", "mixed", "A", "fourA")) as a, np.load(
            pred_path(tuned, 1, 0, "val", "mixed", "B", "fourB")) as b:
        assert set(routed["score"][routed["cls"] < 4]) <= set(a["score"])
        assert set(routed["score"][routed["cls"] >= 4]) <= set(b["score"])
    assert np.bincount(routed["image"]).max() == 300


def test_top_per_image():
    p = {"image": np.array([0, 0, 0, 1]), "score": np.array([0.1, 0.9, 0.5, 0.2]), "cls": np.arange(4)}
    assert top_per_image(p, 2)["cls"].tolist() == [1, 2, 3]


# --- the report on planted predictions
def plant(cfg, finds):
    """Write test predictions in which each state finds exactly the objects of finds[state] and nothing else."""
    prep = Prepared(cfg)
    for state, jobs in plan(cfg, "test", 0.5).items():
        for kind, name in jobs:
            classes = pass_classes(cfg, 1, name, prep.coco_classes)[0]
            rows = [(i, classes.index(o[0]), 0.9, *o[1:5]) for i, r in enumerate(prep.eval_set(1, "test", kind))
                    for o in r["objects"] if o[0] in classes and finds(state, kind, o[0])]
            r = np.array(rows, float).reshape(-1, 7)
            path = pred_path(cfg, 1, 0, "test", kind, state, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, image=r[:, 0].astype(np.int32), cls=r[:, 1].astype(np.int16), score=r[:, 2], box=r[:, 3:])
            write_json(path.with_suffix(".json"), {})


def test_report_arithmetic_on_planted_predictions(tuned):
    """Specialists find their own classes, B also finds dam (an A class), the merge loses vehicle on mixed images.

    Each class is found completely (AP 100) or not at all (AP 0), so every number follows from class counts.
    """
    tuning = read_json(tuning_path(tuned, 1, 0))
    write_json(tuning_path(tuned, 1, 0), tuning | {"shared_weight": 0.5, "cutoffs": dict.fromkeys(tuning["cutoffs"], 0.5)})
    freeze(tuned, 1, 0)
    a, b = group_names(tuned, 1)

    def finds(state, kind, name):
        if kind == "coco":
            return state != PRIMARY or name[0] < "p"  # the merge forgets some COCO classes
        return {"base": False, "A": name in a, "A_half": name in a, "B": name in b or name == "dam", "B_half": name in b,
                "joint": True}.get(state, not (name == "vehicle" and kind == "mixed"))

    plant(tuned, finds)
    prep = Prepared(tuned)
    r = run_metrics(tuned, prep, 1, 0)

    present = {k: {o[0] for rec in prep.eval_set(1, "test", k) for o in rec["objects"]} for k in ("A_only", "B_only", "mixed")}
    mixed = present["mixed"] & set(a + b)
    in_a, in_b = mixed & set(a), mixed & set(b)
    assert "vehicle" in in_b and "dam" in in_a and len(in_b) > 1, "the synthetic data must exercise this case"
    share = 1 - 1 / len(mixed)  # every class but vehicle
    assert r["ap"]["mixed"]["four"]["routed"]["ap50"] == pytest.approx(100)
    assert r["ap"]["mixed"]["eight"]["A"]["ap50"] == pytest.approx(100 * len(in_a) / len(mixed))
    assert r["ap"]["A_only"]["four"]["joint"]["ap50"] == pytest.approx(100)
    assert r["gain_kept"][PRIMARY]["value"] == pytest.approx(share)
    assert r["gain_kept"]["joint"]["value"] == pytest.approx(1) and r["gain_kept_four_names"] == pytest.approx(share)
    assert r["gain_kept"]["dare"]["value"] == pytest.approx(share)
    assert r["routed_minus_merged"]["value"] == pytest.approx(100 * (1 - share))
    assert r["extra_mixed_loss"]["value"] == pytest.approx(100 * (1 - share))  # nothing is lost on A-only and B-only
    assert r["interference"]["A on mixed"]["value"] == pytest.approx(0)
    assert r["interference"]["B on mixed"]["value"] == pytest.approx(100 / len(in_b))
    assert r["interference"]["B on B_only"]["value"] == pytest.approx(0)
    assert r["redundancy"]["A achieves of B's gain"]["value"] == pytest.approx(0)
    assert r["redundancy"]["B achieves of A's gain"]["value"] == pytest.approx(1 / len(in_a))
    assert r["both_found"]["routed"] == 1 and r["both_found"]["base"] == 0
    assert r["coco_ap_change"]["routed"] == 0 and r["coco_ap_change"][PRIMARY] < 0
    low, high = r["gain_kept"][PRIMARY]["interval"]
    assert low <= share <= high

    report(tuned)
    text = (tuning_path(tuned, 1, 0).parents[2] / "report/report.md").read_text()
    assert "SYNTHETIC DATA. NOT AN EXPERIMENTAL RESULT." in text and "Decision: incomplete" in text
    assert f"{100 * share:.1f}%" in text and UNDEFINED in text
    assert (tuning_path(tuned, 1, 0).parents[2] / "report/gain_kept.png").stat().st_size > 10_000


def test_real_reports_are_not_marked_synthetic(tuned):
    """A real run in which nothing is evaluated yet still gives a report, without the synthetic banner."""
    tuned["synthetic"] = False
    report(tuned)
    text = (tuning_path(tuned, 1, 0).parents[2] / "report/report.md").read_text()
    assert "SYNTHETIC" not in text and "Decision: incomplete" in text
