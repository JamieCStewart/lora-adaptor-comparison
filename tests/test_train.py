import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file

from mergedet.data import Prepared, prepare
from mergedet.train import adapter_names, batch_indices, train_adapter
from mergedet.utils import StaleOutput, read_json

WORKER = "tests/train_worker.py"


@pytest.fixture
def cfg(make_cfg):
    cfg = make_cfg()
    prepare(cfg)
    return cfg


def weights(folder):
    return load_file(folder / "final" / "adapter_model.safetensors")


def largest_gap(a, b):
    assert a.keys() == b.keys()
    return max((a[k] - b[k]).abs().max().item() for k in a)


def launch(processes, *args):
    cmd = [sys.executable, WORKER] if processes == 1 else [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={processes}", WORKER]
    return subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, timeout=300)


def test_sampler_covers_each_epoch_once():
    seen = [i for s in range(5) for i in batch_indices(10, 4, s, seed=3)]
    assert sorted(seen[:10]) == sorted(seen[10:]) == list(range(10)) and seen[:10] != seen[10:]
    assert seen != [i for s in range(5) for i in batch_indices(10, 4, s, seed=4)]


def test_adapters_only_see_their_own_names(cfg):
    a, b, joint = (adapter_names(cfg, 1, k) for k in ("A", "B", "joint"))
    assert not set(a) & set(b) and joint == a + b and len(joint) == 8


def test_training_moves_weights_records_run_and_skips_when_done(cfg, tmp_path):
    train_adapter(cfg, tmp_path / "t", 1, "A", 0, 1e-3, 3, save_at=(1,))
    r = read_json(tmp_path / "t/result.json")
    assert len(r["losses"]) == 3 and r["synthetic"] and not (tmp_path / "t/checkpoint.pt").exists()
    assert {"config", "git_commit", "versions", "hardware", "seed", "seconds"} <= r["provenance"].keys()
    assert largest_gap(weights(tmp_path / "t"), load_file(tmp_path / "t/step1/adapter_model.safetensors")) > 0
    before = (tmp_path / "t/result.json").stat().st_mtime_ns
    train_adapter(cfg, tmp_path / "t", 1, "A", 0, 1e-3, 3)
    assert (tmp_path / "t/result.json").stat().st_mtime_ns == before
    with pytest.raises(StaleOutput):
        train_adapter(cfg, tmp_path / "t", 1, "A", 0, 3e-3, 3)


def test_periodic_checkpoint(cfg, make_cfg, tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(torch, "save", lambda obj, path: (saved.append(obj["step"]), open(path, "w").close()))
    train_adapter(make_cfg("train.checkpoint_minutes=0"), tmp_path / "t", 1, "A", 0, 1e-3, 3)
    assert saved == [1, 2]


def test_interrupt_and_resume_matches_uninterrupted(cfg, tmp_path):
    train_adapter(cfg, tmp_path / "whole", 1, "A", 0, 1e-3, 6)
    first = launch(1, tmp_path / "cut", 6, 3, 0)
    assert first.returncode == 143, first.stderr
    assert torch.load(tmp_path / "cut/checkpoint.pt", weights_only=False)["step"] == 3
    train_adapter(cfg, tmp_path / "cut", 1, "A", 0, 1e-3, 6)
    assert largest_gap(weights(tmp_path / "whole"), weights(tmp_path / "cut")) == 0
    assert read_json(tmp_path / "whole/result.json")["losses"] == read_json(tmp_path / "cut/result.json")["losses"]


def test_sigterm_on_the_last_step_still_stops_the_program(cfg, tmp_path):
    done = launch(1, tmp_path / "t", 2, 2, 0)
    assert done.returncode == 143 and (tmp_path / "t/result.json").exists()


def test_two_processes_match_one(cfg, tmp_path):
    """Gradients are summed in another order, so the results agree to rounding, not bit for bit. The tolerance is
    1% of what training changes. Adam divides by the gradient's size, which magnifies rounding of tiny gradients."""
    train_adapter(cfg, tmp_path / "one", 1, "A", 0, 1e-3, 4, save_at=(1,))
    cut = launch(2, tmp_path / "two", 4, 2, 1)  # only rank 1 gets SIGTERM; both must stop at the same step
    assert cut.returncode != 0
    assert torch.load(tmp_path / "two/checkpoint.pt", weights_only=False)["step"] == 2
    done = launch(2, tmp_path / "two", 4)
    assert done.returncode == 0, done.stderr
    one, two = weights(tmp_path / "one"), weights(tmp_path / "two")
    moved = largest_gap(one, load_file(tmp_path / "one/step1/adapter_model.safetensors"))
    assert largest_gap(one, two) < 0.01 * moved
    a, b = (read_json(tmp_path / n / "result.json")["losses"] for n in ("one", "two"))
    assert a == pytest.approx(b, rel=1e-4)
    assert len(Prepared(cfg).train(1, "A")) >= 4


def test_batch_must_divide_over_processes(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr("mergedet.train.world", lambda: 3)
    with pytest.raises(ValueError, match="cannot be split"):
        train_adapter(cfg, tmp_path / "t", 1, "A", 0, 1e-3, 1)
