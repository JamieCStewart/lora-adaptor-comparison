"""Train one LoRA adapter: resumable, on one or more processes, with a fixed global batch."""
import os
import random
import signal
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from mergedet.cache import Runner, prefetch
from mergedet.config import group_names, run_name
from mergedet.data import Prepared
from mergedet.model import Prompt, add_adapter, detection_loss, load_model, lora_targets, make_labels
from mergedet.utils import (
    StaleOutput,
    barrier,
    completed,
    device,
    log,
    provenance,
    rank,
    read_json,
    sha,
    world,
    write_json,
)

ADAPTERS = ("A", "B", "joint")


class Interrupted(SystemExit):
    """SIGTERM arrived and the state was saved. Exit code 143, the usual one for SIGTERM."""

    def __init__(self):
        super().__init__(143)


# --- what to run ---------------------------------------------------------------------------------
def run_dir(cfg, grouping, seed):
    return Path(cfg.paths.output) / "runs" / run_name(grouping, seed)


def adapter_names(cfg, grouping, adapter):
    """The class names an adapter is trained and prompted with. Never the other group's."""
    a, b = group_names(cfg, grouping)
    return {"A": a, "B": b, "joint": a + b}[adapter]


def adapter_rank(cfg, adapter):
    return cfg.lora.joint_rank if adapter == "joint" else cfg.lora.rank


def adapter_steps(cfg, adapter):
    return cfg.train.joint_steps if adapter == "joint" else cfg.train.steps


def train_settings(cfg):
    """The training settings that can change a result."""
    skip = ("checkpoint_minutes", "gradient_checkpointing", "length_check_steps", "length_check_rise", "steps", "joint_steps")
    return {k: v for k, v in cfg.train.items() if k not in skip}


# --- sampling ------------------------------------------------------------------------------------
def batch_indices(n, batch, step, seed):
    """Images of a global step: a new shuffle each epoch. Depends only on the arguments, so resuming is exact."""
    out = []
    for k in range(step * batch, (step + 1) * batch):
        epoch, position = divmod(k, n)
        out.append(int(np.random.default_rng([seed, epoch]).permutation(n)[position]))
    return out


# --- random state --------------------------------------------------------------------------------
def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def _set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


# --- training ------------------------------------------------------------------------------------
def train_adapter(cfg, folder, grouping, adapter, seed, lr, steps, save_at=(), use_cache=None, prefill=False):
    """Train and write folder/final (a PEFT adapter) and folder/result.json. Resumes from folder/checkpoint.pt."""
    folder, prep, t = Path(folder), Prepared(cfg), cfg.train
    use_cache = cfg.cache.enabled if use_cache is None else use_cache
    settings = {
        "data": prep.hash, "model": cfg.model, "lora_rank": adapter_rank(cfg, adapter), "grouping": grouping,
        "adapter": adapter, "names": adapter_names(cfg, grouping, adapter), "seed": seed, "lr": lr, "steps": steps,
        "train": train_settings(cfg),
        "cache": use_cache,
    }
    if completed(folder / "result.json", settings):
        return
    if t.batch_size % world():
        raise ValueError(f"global batch size {t.batch_size} cannot be split over {world()} processes")
    folder.mkdir(parents=True, exist_ok=True)
    started, dev = time.time(), device()
    model, tokenizer, processor = load_model(cfg)
    model.config.auxiliary_loss = t.aux_loss
    init_seed = 1000 * seed + ADAPTERS.index(adapter)
    net = add_adapter(model, "default", adapter_rank(cfg, adapter), lora_targets(model), init_seed).to(dev)
    prompt, runner = Prompt(settings["names"], tokenizer), Runner(cfg, model, processor, use_cache)
    records = prep.train(grouping, adapter)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=t.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, t.warmup_steps)))
    step, losses, seconds, step_times = 0, [], 0.0, []

    checkpoint = folder / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)  # our own file
        if state["settings_hash"] != sha(settings):
            raise StaleOutput(f"{checkpoint} was made with different settings; move it away to start again")
        set_peft_model_state_dict(net, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        step, losses, seconds = state["step"], state["losses"], state["seconds"]
        if state["sampler"] != {"seed": init_seed, "next_index": step * t.batch_size, "images": len(records)}:
            raise RuntimeError(f"{checkpoint}: sampler state does not match this run")
        if rank() < len(state["rng"]):
            _set_rng_state(state["rng"][rank()])
        log.info("resuming %s at step %d", folder, step)

    def save_checkpoint():
        rng = [_rng_state()]
        if world() > 1:
            rng = [None] * world()
            dist.all_gather_object(rng, _rng_state())
        if rank() == 0:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"adapter": get_peft_model_state_dict(net), "optimizer": opt.state_dict(),
                        "scheduler": schedule.state_dict(), "step": step, "losses": losses, "rng": rng,
                        "sampler": {"seed": init_seed, "next_index": step * t.batch_size, "images": len(records)},
                        "seconds": seconds + time.time() - started, "settings_hash": sha(settings)}, tmp)
            os.replace(tmp, checkpoint)
        log.info("saved %s at step %d", checkpoint, step)

    def save_adapter(name):
        if rank() == 0:
            net.save_pretrained(folder / name, save_embedding_layers=False)
        barrier()

    def load_batch(s):
        ids = batch_indices(len(records), t.batch_size, s, init_seed)[rank()::world()]
        return [records[i] for i in ids], [runner.load(records[i]) for i in ids]

    prefill_seconds = None
    if prefill:  # so that timing a cached run measures reading, not filling
        needed = sorted({i for s in range(step, steps) for i in batch_indices(len(records), t.batch_size, s, init_seed)})
        begin = time.time()
        for item in prefetch(lambda i: runner.load(records[i]), needed[rank()::world()]):
            if "pixels" in item:
                runner._fill(item)
        barrier()
        prefill_seconds = round(time.time() - begin, 2)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stop = []
    old_handler = signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    last_save = tick = time.time()
    try:
        for batch_records, items in prefetch(load_batch, range(step, steps), ahead=4):
            labels = make_labels(batch_records, prompt, dev)
            outputs = runner.forward(net, items, prompt, labels)
            boxes = max(1, sum(len(x["class_labels"]) for x in labels))
            loss = detection_loss(outputs, labels, model.config, t.encoder_loss) * boxes  # a sum over local boxes
            opt.zero_grad()
            loss.backward()

            # Sum over processes, then divide by the global box count: the same gradient as one process.
            due = time.time() - last_save > 60 * t.checkpoint_minutes
            shared = torch.tensor([boxes, loss.item(), bool(stop), due], dtype=torch.float64, device=dev)
            if world() > 1:
                dist.all_reduce(shared)
                flat = torch.cat([p.grad.flatten() for p in params])
                dist.all_reduce(flat)
                for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
                    p.grad.copy_(g.view_as(p))
            total_boxes, total_loss, any_stop, any_due = shared.tolist()
            mean_loss = total_loss / total_boxes
            if not np.isfinite(mean_loss):
                raise FloatingPointError(f"loss is {mean_loss} at step {step} of {folder}")
            for p in params:
                p.grad /= total_boxes
            torch.nn.utils.clip_grad_norm_(params, t.grad_clip)
            opt.step()
            schedule.step()

            step += 1
            losses.append(round(mean_loss, 6))
            step_times.append(time.time() - tick)
            tick = time.time()
            if step % 50 == 0 or step == steps:
                log.info("%s step %d/%d loss %.4f", folder, step, steps, np.mean(losses[-50:]))
            if step in save_at:
                save_adapter(f"step{step}")
            if step < steps and (any_stop or any_due):
                save_checkpoint()
                last_save = tick = time.time()
                if any_stop:
                    raise Interrupted
    finally:
        signal.signal(signal.SIGTERM, old_handler)

    save_adapter("final")
    memory = None
    if dev.type == "cuda":
        peak = torch.tensor([torch.cuda.max_memory_reserved() / 1e9], device=dev)
        if world() > 1:
            dist.all_reduce(peak, dist.ReduceOp.MAX)
        memory = round(peak.item(), 3)
    if rank() == 0:
        write_json(folder / "result.json", {
            "settings": settings, "settings_hash": sha(settings), "losses": losses,
            "seconds": round(seconds + time.time() - started, 2), "prefill_seconds": prefill_seconds,
            "median_step_seconds": statistics.median(step_times[5:] or step_times) if step_times else None,
            "peak_gpu_memory_gb": memory, "synthetic": cfg.synthetic, "provenance": provenance(cfg, seed, started)})
        checkpoint.unlink(missing_ok=True)
    barrier()
    if step_times and any_stop:  # SIGTERM arrived during the last step
        raise Interrupted


def pilot_path(cfg):
    return Path(cfg.paths.output) / "pilot" / "result.json"


def chosen_lr(cfg):
    if not pilot_path(cfg).exists():
        raise FileNotFoundError(f"{pilot_path(cfg)} is missing: run `mergedet pilot` first")
    return read_json(pilot_path(cfg))["best_lr"]


def train_run(cfg, grouping, seed, only=ADAPTERS):
    lr = chosen_lr(cfg)
    for adapter in only:
        steps = adapter_steps(cfg, adapter)
        first = (grouping, seed, adapter) == (cfg.pilot.grouping, 0, "A")
        # The step that the length check compares the last one with.
        save_at = (steps - cfg.train.length_check_steps,) if first else ()
        train_adapter(cfg, run_dir(cfg, grouping, seed) / adapter, grouping, adapter, seed, lr, steps, save_at)
        if first:
            from mergedet.gates import length_check

            length_check(cfg)
