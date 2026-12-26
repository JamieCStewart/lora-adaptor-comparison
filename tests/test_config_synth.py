import xml.etree.ElementTree as ET

import pytest

from mergedet.classes import DIOR_CLASSES, canonical, unused_classes
from mergedet.cli import main
from mergedet.config import load_config


@pytest.mark.parametrize("raw,name", [
    ("Expressway-toll-station", "expressway toll station"), ("Expressway-Service-area", "expressway service area"),
    ("golffield", "golf course"), ("trainstation", "train station"), ("train station", "train station"),
    ("ground_track_field", "ground track field"), ("Harbour", "harbor"),
])
def test_class_spellings(raw, name):
    assert canonical(raw) == name


@pytest.mark.parametrize("bad", ["helicopter", "", "ship2", "bridge/dam"])
def test_unknown_class_fails(bad):
    with pytest.raises(ValueError):
        canonical(bad)


def test_config_inherits_and_overrides(monkeypatch):
    monkeypatch.setenv("DIOR_ROOT", "/somewhere")
    real = load_config("configs/dior.yaml", ["train.steps=5", "eval.top_k=7"])
    assert (real.paths.dior, real.train.steps, real.eval.top_k, real.synthetic) == ("/somewhere", 5, 7, False)
    synth = load_config("configs/synthetic.yaml")
    assert synth.synthetic and synth.train.batch_size == real.train.batch_size == 4
    with pytest.raises(KeyError):
        load_config("configs/dior.yaml", ["train.stesp=5"])


def test_experiment_settings_match_the_spec():
    c = load_config("configs/dior.yaml")
    assert (c.train.steps, c.train.joint_steps, c.lora.rank, c.lora.joint_rank) == (800, 1600, 16, 32)
    assert c.pilot.learning_rates == [1e-4, 3e-4, 1e-3] and c.pilot.steps == 400
    assert (c.data.train_per_adapter, c.data.test_max, c.data.coco_sample) == (1000, 1000, 1000)
    assert [tuple(r) for s in c.stages.values() for r in s] == [(1, 0), (2, 0), (3, 0), (1, 1)]
    for g in c.groupings.values():
        assert len(unused_classes(g.A, g.B)) == 12


def test_synthetic_dataset_layout(synth_root):
    xmls = list((synth_root / "DIOR/Annotations/Horizontal Bounding Boxes").glob("*.xml"))
    assert 55 <= len(xmls) <= 70
    names = {canonical(n.text) for x in xmls for n in ET.parse(x).iter("name")}
    assert names == set(DIOR_CLASSES)


def test_cli_synth(tmp_path, capsys):
    main(["synth", "--out", str(tmp_path / "s"), "--dry-run"])
    assert not (tmp_path / "s").exists()
    main(["synth", "--out", str(tmp_path / "s")])
    assert (tmp_path / "s/DIOR/ImageSets/Main/train.txt").exists()
