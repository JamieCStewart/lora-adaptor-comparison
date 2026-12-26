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
