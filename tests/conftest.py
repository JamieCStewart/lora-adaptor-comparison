import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the tiny model is fastest on one thread; must precede torch

import pytest

from mergedet.config import load_config
from mergedet.synth import make_synthetic


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    make_synthetic(root, load_config("configs/synthetic.yaml").groupings)
    return root


@pytest.fixture
def make_cfg(synth_root, tmp_path, monkeypatch):
    """Synthetic config writing to a fresh output folder."""
    monkeypatch.setenv("SYNTH_ROOT", str(synth_root))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    return lambda *overrides: load_config("configs/synthetic.yaml", overrides)


@pytest.fixture(scope="session")
def trained(synth_root, tmp_path_factory):
    """Config of a run whose three adapters are trained. Shared: tests must not change its adapters."""
    from mergedet.data import prepare
    from mergedet.train import ADAPTERS, run_dir, train_adapter

    out = tmp_path_factory.mktemp("trained")
    cfg = load_config("configs/synthetic.yaml", [
        f"paths.dior={synth_root}/DIOR", f"paths.coco_images={synth_root}/coco/val2017",
        f"paths.coco_annotations={synth_root}/coco/annotations/instances_val2017.json",
        f"paths.output={out}/out", f"paths.cache={out}/cache"])
    prepare(cfg)
    for name in ADAPTERS:
        train_adapter(cfg, run_dir(cfg, 1, 0) / name, 1, name, 0, 1e-2, 3)
    return cfg
