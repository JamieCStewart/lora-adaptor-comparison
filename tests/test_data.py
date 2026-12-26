import copy
import itertools
import os

import pytest

from mergedet.cli import main
from mergedet.config import group_names
from mergedet.data import (
    Prepared,
    kind_of,
    make_splits,
    near_duplicates,
    parse_voc,
    phash,
    prepare,
    read_dior,
)
from mergedet.gates import gate0, gate0_path, pair_counts
from mergedet.utils import StaleOutput, read_json


@pytest.fixture
def prep(make_cfg):
    cfg = make_cfg()
    prepare(cfg)
    return Prepared(cfg)


def test_no_mixed_image_in_training_and_equal_sizes(prep):
    sizes = set()
    for g in prep.cfg.groupings:
        a, b = group_names(prep.cfg, g)
        for adapter, kind in (("A", "A_only"), ("B", "B_only")):
            records = prep.train(g, adapter)
            assert {kind_of(r, a, b) for r in records} == {kind}
            sizes.add(len(records))
        assert {kind_of(r, a, b) for r in prep.train(g, "joint")} == {"A_only", "B_only"}
        assert len(prep.train(g, "joint")) == 2 * len(prep.train(g, "A"))
    assert len(sizes) == 1 and sizes.pop() > 0


def test_splits_do_not_overlap_and_follow_official_lists(prep):
    for g, s in prep.splits["groupings"].items():
        used = {split: set(itertools.chain(*s[split].values())) for split in ("train", "val", "test")}
        for split, ids in used.items():
            assert ids and all(prep.index[i]["split"] == split for i in ids), g
        assert not (used["train"] & used["val"] or used["train"] & used["test"] or used["val"] & used["test"])
        assert not set(s["train"]["A"]) & set(s["train"]["B"])


def test_test_sets_hold_what_they_claim(prep):
    for g in prep.cfg.groupings:
        a, b = group_names(prep.cfg, g)
        for kind in ("A_only", "B_only", "mixed"):
            assert {kind_of(r, a, b) for r in prep.eval_set(g, "test", kind)} == {kind}
        for r in prep.eval_set(g, "test", "other"):
            assert any(o[0] not in a + b for o in r["objects"])


def test_splits_deterministic_for_a_seed(prep):
    cfg = copy.deepcopy(prep.cfg)
    cfg["data"]["train_per_adapter"] = 2
    shuffled = dict(reversed(list(prep.index.items())))
    first, again = make_splits(prep.index, {}, cfg), make_splits(shuffled, {}, cfg)
    assert first == again
    cfg["data"]["split_seed"] = 1
    assert make_splits(prep.index, {}, cfg) != first


def test_size_is_smallest_available_count(prep):
    s = make_splits(prep.index, {}, prep.cfg)
    assert s["train_images_per_adapter"] == min(v[k] for v in s["available_training"].values() for k in "AB")


def test_near_duplicate_is_dropped_from_training(prep):
    dup = prep.splits["near_duplicates"]
    assert len(dup) == 1
    planted = max(prep.index)  # the generator writes the re-encoded copy last
    assert dup == {planted: f"{int(planted) - 1:05d}"} and prep.index[dup[planted]]["split"] == "test"
    assert all(planted not in ids for s in prep.splits["groupings"].values() for ids in s["train"].values())


def test_hamming_distance_threshold():
    hashes = {"t1": 0b1111, "t2": 0b1, "r": 0}
    assert near_duplicates(hashes, ["t1", "t2"], ["r"], 3) == {"t2": "r"}
    assert set(near_duplicates(hashes, ["t1", "t2"], ["r"], 4)) == {"t1", "t2"}


def test_unknown_class_and_oriented_boxes_fail(tmp_path):
    xml = "<annotation><size><width>9</width><height>9</height></size><object><name>{}</name>{}</object></annotation>"
    box = "<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox>"
    f = tmp_path / "a.xml"
    f.write_text(xml.format("submarine", box))
    with pytest.raises(ValueError, match="submarine"):
        parse_voc(f)
    f.write_text(xml.format("ship", "<robndbox/>"))
    with pytest.raises(ValueError, match="horizontal"):
        parse_voc(f)
    f.write_text(xml.format("ship", box))
    assert parse_voc(f) == (9, 9, [["ship", 1, 1, 5, 5, 0]], 0)


def test_missing_files_fail(synth_root, tmp_path):
    import shutil

    shutil.copytree(synth_root / "DIOR", tmp_path / "DIOR")
    next((tmp_path / "DIOR/JPEGImages-test").glob("*.jpg")).unlink()
    with pytest.raises(FileNotFoundError, match="lack an image"):
        read_dior(tmp_path / "DIOR")


def test_changed_settings_are_not_silently_reused(make_cfg):
    prepare(make_cfg())
    prepare(make_cfg())  # skipped
    with pytest.raises(StaleOutput):
        prepare(make_cfg("data.split_seed=5"))


def test_pair_counts():
    def rec(*names):
        return {"objects": [[n, 0, 0, 1, 1, 0] for n in names]}

    pairs = pair_counts([rec("ship", "ship", "vehicle"), rec("ship", "harbor", "vehicle"), rec("dam", "airport")],
                        ["ship", "harbor", "dam"], ["vehicle", "airport"])
    assert pairs == {("ship", "vehicle"): 2, ("harbor", "vehicle"): 1, ("dam", "airport"): 1}


def test_gate0_reports_and_exports(prep, make_cfg):
    gate0(prep.cfg)
    result = read_json(gate0_path(prep.cfg))
    assert not result["passed"] and set(result["groupings"]) == {"1", "2", "3"}
    assert result["groupings"]["1"]["available_training"]["A"] > 0
    folder = gate0_path(prep.cfg).parent / "label_check/grouping1"
    assert list(folder.glob("*.jpg")) and (folder / "label_check.csv").exists()
    gate0_path(prep.cfg).unlink()
    gate0(make_cfg("gates.mixed_min=1", "gates.pair_max_share=1.0"))
    assert read_json(gate0_path(prep.cfg))["passed"]


@pytest.mark.parametrize("command", [
    "prepare", "gate0", "gate1", "pilot", "train", "merge", "freeze", "evaluate --split val", "evaluate --split test", "report",
    "run-stage 1", "run-stage 2", "run-stage 3"])
def test_dry_run_writes_nothing(make_cfg, capsys, command):
    cfg = make_cfg()
    main([*command.split(), "--config", "configs/synthetic.yaml", "--dry-run"])
    printed = capsys.readouterr().out
    assert "[to do]" in printed and str(cfg.paths.output) in printed
    assert not os.path.exists(cfg.paths.output) and not os.path.exists(cfg.paths.cache)


@pytest.mark.skipif("DIOR_SAMPLE" not in os.environ, reason="set DIOR_SAMPLE to a folder with real DIOR files")
def test_real_dior_sample_parses():
    """Optional smoke test. The sample needs *.xml files, and images for the hash check."""
    from pathlib import Path

    root = Path(os.environ["DIOR_SAMPLE"])
    xmls = [p for p in root.rglob("*.xml") if "oriented" not in str(p).lower()][:50]
    assert xmls and sum(len(parse_voc(p)[2]) for p in xmls) > 0
    for p in list(root.rglob("*.jpg"))[:50]:
        assert phash(p)[1] == (800, 800)
