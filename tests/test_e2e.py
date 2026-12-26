"""run-stage on synthetic data, through the command line, in separate processes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e


def mergedet(*args, env, processes=1):
    start = [sys.executable, "-m"]
    if processes > 1:
        start += ["torch.distributed.run", "--standalone", f"--nproc_per_node={processes}", "-m"]
    return subprocess.run([*start, "mergedet", *args], env=env, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    env = os.environ | {"SYNTH_ROOT": str(root / "data"), "OUTPUT_DIR": str(root / "out"), "CACHE_DIR": str(root / "cache")}
    made = mergedet("synth", "--out", str(root / "data"), env=env)
    assert made.returncode == 0, made.stderr
    return env


def test_run_stage_1(env):
    out, config = Path(env["OUTPUT_DIR"]), ("--config", "configs/synthetic.yaml")
    dry = mergedet("run-stage", "1", "--dry-run", *config, env=env)
    assert dry.returncode == 0 and dry.stdout.count("[to do]") == 10 and not out.exists()

    started = time.time()
    run = mergedet("run-stage", "1", *config, env=env)
    assert run.returncode == 0, run.stderr[-3000:]
    assert time.time() - started < 600
    text = (out / "report/report.md").read_text()
    assert "SYNTHETIC DATA. NOT AN EXPERIMENTAL RESULT." in text and "Grouping 1, seed 0" in text
    results = json.loads((out / "report/results.json").read_text())
    assert results["synthetic"] and len(results["runs"]) == 1
    assert json.loads((out / "gates/gate3_g1_s0.json").read_text())["passed"]

    # Again: everything is skipped.
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file() and "report" not in p.parts}
    again = mergedet("run-stage", "1", *config, env=env)
    assert again.returncode == 0, again.stderr[-3000:]
    assert stamps == {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file() and "report" not in p.parts}


def test_run_stage_on_two_processes(env):
    env = env | {"OUTPUT_DIR": env["OUTPUT_DIR"] + "_two"}
    run = mergedet("run-stage", "1", "--config", "configs/synthetic.yaml", env=env, processes=2)
    assert run.returncode == 0, run.stderr[-3000:]
    assert (Path(env["OUTPUT_DIR"]) / "report/report.md").exists()


def test_a_failed_gate_stops_the_stage(env):
    env = env | {"OUTPUT_DIR": env["OUTPUT_DIR"] + "_gate"}
    run = mergedet("run-stage", "1", "--config", "configs/synthetic.yaml", "--set", "gates.enforce=true", env=env)
    assert run.returncode != 0 and "gate0 FAILED for grouping 1" in run.stderr
    assert not (Path(env["OUTPUT_DIR"]) / "runs").exists()
