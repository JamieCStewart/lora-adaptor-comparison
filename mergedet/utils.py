"""Files, provenance, process group and logging."""
import gc
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist

log = logging.getLogger("mergedet")


# --- files ---------------------------------------------------------------------------------------
def sha(data):
    """Short hash of bytes, or of anything JSON can hold."""
    if not isinstance(data, bytes):
        data = json.dumps(data, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()[:16]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


class StaleOutput(RuntimeError):
    pass


def completed(path, settings):
    """True if `path` was produced with these settings. Raises if it holds results of other settings."""
    path = Path(path)
    if not path.exists():
        return False
    found = read_json(path).get("settings_hash")
    if found != sha(settings):
        raise StaleOutput(
            f"{path} was made with different settings (or data). Use another paths.output, or move it away first.")
    log.info("skip: %s is complete", path)
    return True


# --- provenance ----------------------------------------------------------------------------------
def provenance(cfg, seed=None, started=None):
    def git(*args):
        r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent)
        return r.stdout.strip() if r.returncode == 0 else None

    cuda = torch.cuda.is_available()
    return {
        "config": cfg,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "versions": {"python": platform.python_version()}
        | {p: version(p) for p in ("torch", "torchvision", "transformers", "peft", "numpy", "scipy", "pillow")},
        "hardware": {
            "cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else [],
            "cuda": torch.version.cuda if cuda else None, "processes": world(),
        },
        "seed": seed,
        "command": sys.argv,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": None if started is None else round(time.time() - started, 2),
    }


# --- processes -----------------------------------------------------------------------------------
def init_processes():
    """Join the torchrun group if there is one, and set up logging."""
    if int(os.environ.get("WORLD_SIZE", 1)) > 1 and not dist.is_initialized():
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        # Long timeout: rank 1 waits while rank 0 hashes images or bootstraps.
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=6))
    logging.basicConfig(level=logging.INFO if rank() == 0 else logging.WARNING, force=True,
                        format=f"%(asctime)s r{rank()} %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def barrier():
    if world() > 1:
        dist.barrier()


def on_main(fn, *args, **kwargs):
    """Run on rank 0 only; the others wait. All ranks fail together. Returns nothing."""
    error = None
    if rank() == 0:
        try:
            fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - passed on to every rank below
            error = e
    if world() > 1:
        flag = [None if error is None else f"{type(error).__name__}: {error}"]
        dist.broadcast_object_list(flag, src=0)
        if error is None and flag[0]:
            raise RuntimeError(f"rank 0 failed: {flag[0]}")
    if error is not None:
        raise error


def device():
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def free_memory():
    """Release models that are no longer used. They sit in reference cycles, so `del` alone keeps them on the GPU."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
