"""Gates 1 and 2 under failure, and releasing models."""
import weakref

import pytest

from mergedet import train
from mergedet.cache import Runner
from mergedet.data import prepare
from mergedet.gates import gate1, gate_path, pilot
from mergedet.model import load_model
from mergedet.train import chosen_lr
from mergedet.utils import read_json


def test_gate1_keeps_the_coco_result_when_training_fails(make_cfg, monkeypatch):
    cfg = make_cfg()
    prepare(cfg)
    real = train.train_adapter

    def out_of_memory(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(train, "train_adapter", out_of_memory)
    with pytest.raises(RuntimeError, match="out of memory"):
        gate1(cfg)
    stamp = gate_path(cfg, "coco_base").stat().st_mtime_ns
    monkeypatch.setattr(train, "train_adapter", real)
    gate1(make_cfg("train.gradient_checkpointing=true"))
    result = read_json(gate_path(cfg, "gate1"))
    assert gate_path(cfg, "coco_base").stat().st_mtime_ns == stamp and result["coco_images"] == 8
    assert all(t["median_step_seconds"] > 0 for t in result["timing"].values())


def test_failed_pilot_can_be_repeated_with_other_rates(make_cfg):
    cfg = make_cfg("pilot.learning_rates=[0.001]", "pilot.steps=1")
    prepare(cfg)
    pilot(cfg)
    assert not read_json(gate_path(cfg, "gate2"))["passed"] and chosen_lr(cfg) == 1e-3
    pilot(make_cfg("pilot.learning_rates=[0.002]", "pilot.steps=1"))
    assert chosen_lr(cfg) == 2e-3


def test_loading_a_model_frees_the_last_one(make_cfg):
    cfg = make_cfg()
    model, _, processor = load_model(cfg)
    runner = Runner(cfg, model, processor, use_cache=False)
    runner.conv.forward = runner._run_conv  # the cycle that `forward` creates
    gone = weakref.ref(model)
    del model, runner
    load_model(cfg)
    assert gone() is None
