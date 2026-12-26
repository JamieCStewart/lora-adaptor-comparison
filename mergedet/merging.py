"""All weight states of one run (specialists, merges, TIES, DARE) and gate 3."""
from contextlib import contextmanager
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

from mergedet.cache import Runner
from mergedet.config import group_names, run_name
from mergedet.data import Prepared
from mergedet.gates import write_gate
from mergedet.model import Prompt, check_adapter, load_model, lora_targets
from mergedet.train import ADAPTERS, run_dir
from mergedet.utils import completed, device, log, sha


# --- merges on the full weight change ------------------------------------------------------------
def ties(delta_a, delta_b, weights=(0.5, 0.5), density=0.2):
    """TIES: keep each change's largest entries, take the majority sign, average the entries that agree."""
    deltas = []
    for d in (delta_a, delta_b):
        k = max(1, round(density * d.numel()))
        threshold = d.abs().flatten().kthvalue(d.numel() - k + 1)[0]
        deltas.append(torch.where(d.abs() >= threshold, d, 0))
    stacked = torch.stack([w * d for w, d in zip(weights, deltas, strict=True)])
    sign = stacked.sum(0).sign()
    overall = stacked.sum().sign()
    sign = torch.where(sign == 0, overall if overall != 0 else torch.ones_like(overall), sign)
    keep = (stacked.sign() == sign) & (stacked != 0)
    shape = (-1, *[1] * delta_a.dim())
    weight = (keep * torch.tensor(weights, dtype=stacked.dtype, device=stacked.device).view(shape)).sum(0)
    return torch.where(weight > 0, (stacked * keep).sum(0) / weight.clamp(min=1e-12), 0)


def dare(delta_a, delta_b, generator, weights=(0.5, 0.5), drop=0.5):
    """DARE: drop entries at random, rescale the rest by 1/(1-drop), then take the weighted sum."""
    out = torch.zeros_like(delta_a)
    for w, d in zip(weights, (delta_a, delta_b), strict=True):
        keep = torch.rand(d.shape, generator=generator).to(d.device) >= drop  # drawn on CPU: same on any device
        out += w * d * keep / (1 - drop)
    return out


# --- weight states -------------------------------------------------------------------------------
def merge_name(weight):
    return f"merge_{weight:g}"


def peft_name(state):
    """The adapter name used inside PEFT.

    An adapter must not be called "A" or "B": PEFT then confuses it with lora_A / lora_B when loading, warns, and
    leaves lora_B at zero, so the adapter does nothing. Dots are not allowed either.
    """
    return {"A": "specialist_a", "B": "specialist_b"}.get(state, state.replace(".", "p"))


def check_loaded(net, name, path):
    """Every weight in the file must be in the model."""
    want, got = load_file(path / "adapter_model.safetensors"), get_peft_model_state_dict(net, adapter_name=name)
    if want.keys() != got.keys() or any(not torch.equal(want[k], got[k].cpu()) for k in want):
        raise RuntimeError(f"adapter {path} did not load completely")


class Arms:
    """The base model with adapters A, B and joint, and every state derived from them.

    States: base, A, B, joint, both (A and B active together), A_half, B_half, merge_<w> (exact, w/w),
    linear (PEFT), ties, dare_<draw>.
    """

    def __init__(self, cfg, paths, seed=0):
        """paths: {state name: folder of its trained PEFT adapter}."""
        self.cfg, self.seed = cfg, seed
        self.model, self.tokenizer, self.processor = load_model(cfg)
        self.targets = lora_targets(self.model)
        self.net = None
        for name, path in paths.items():
            if not (path / "adapter_model.safetensors").exists():
                raise FileNotFoundError(f"no trained adapter in {path}: run `mergedet train` first")
            inner = peft_name(name)
            if self.net is None:
                self.net = PeftModel.from_pretrained(self.model, path, adapter_name=inner)
            else:
                self.net.load_adapter(path, adapter_name=inner)
            check_adapter(self.net, inner, self.targets)
            check_loaded(self.net, inner, path)
        self.net.to(device()).eval()
        self.runner = Runner(cfg, self.model, self.processor)

    def layers(self):
        modules = dict(self.net.base_model.model.named_modules())
        return {t: modules[t] for t in self.targets}

    def delta(self, name):
        """Weight change of a state that is an adapter, per layer."""
        name = peft_name(name)
        return {n: (m.lora_B[name].weight @ m.lora_A[name].weight * m.scaling[name]).detach()
                for n, m in self.layers().items()}

    def ensure(self, state):
        """Build a state that is itself an adapter."""
        if peft_name(state) in self.net.peft_config:
            return
        if state in ("A_half", "B_half"):
            sources, weights, how = [state[0]], [0.5], "cat"
        elif state == "linear":
            sources, weights, how = ["A", "B"], [0.5, 0.5], "linear"
        elif state.startswith("merge_"):
            sources, weights, how = ["A", "B"], [float(state[6:])] * 2, "cat"
        else:
            raise ValueError(f"unknown state {state!r}")
        self.combine(state, sources, weights, how)

    def combine(self, name, sources, weights, how="cat"):
        self.net.base_model.add_weighted_adapter([peft_name(s) for s in sources], weights, peft_name(name),
                                                 combination_type=how)
        check_adapter(self.net, peft_name(name), self.targets)

    def dense_delta(self, state):
        a, b = self.delta("A"), self.delta("B")
        m = self.cfg.merge
        if state == "ties":
            return {n: ties(a[n], b[n], density=m.ties_density) for n in a}
        generator = torch.Generator().manual_seed(1000 * self.seed + int(state.removeprefix("dare_")))
        return {n: dare(a[n], b[n], generator, drop=m.dare_drop) for n in a}

    @contextmanager
    def active(self, state):
        """Put the model in a state. Base weights are the same, bit for bit, afterwards."""
        if state == "base":
            with self.net.disable_adapter():
                yield self.net
        elif state == "ties" or state.startswith("dare_"):
            with self._dense(self.dense_delta(state)):
                yield self.net
        else:
            if state == "both":
                self.net.base_model.set_adapter([peft_name("A"), peft_name("B")])
            else:
                self.ensure(state)
                self.net.base_model.set_adapter(peft_name(state))
            yield self.net

    @contextmanager
    def _dense(self, deltas):
        layers = self.layers()
        saved = {n: layers[n].base_layer.weight.detach().clone() for n in deltas}
        try:
            for n, d in deltas.items():
                layers[n].base_layer.weight.data += d
            with self.net.disable_adapter():
                yield
        finally:
            for n, w in saved.items():
                layers[n].base_layer.weight.data.copy_(w)


# --- gate 3 --------------------------------------------------------------------------------------
def _gap(a, b):
    finite = a.isfinite()
    if not torch.equal(finite, b.isfinite()):
        return float("inf")
    return (a[finite] - b[finite]).abs().max().item()


def merge_checks(arms, records, prompt, tolerance=1e-4):
    """The merge identities, as {check: {"value", "limit", "passed"}}.

    Outputs are compared in double precision. In single precision, rounding can swap two nearly tied proposals,
    which changes the outputs of those queries although the merge is correct.
    """
    net, runner = arms.net, arms.runner
    result = {}

    def check(name, value, limit, above=False):
        result[name] = {"value": value, "limit": limit, "passed": value > limit if above else value <= limit}

    a, b, half = arms.delta("A"), arms.delta("B"), "merge_0.5"
    for state in (half, "merge_1", "linear", "A_half", "B_half"):
        arms.ensure(state)
    if "check_1_0" not in net.peft_config:
        arms.combine("check_1_0", ["A", "B"], [1.0, 0.0])

    def relative(got, want):
        """Largest error over all layers, relative to the largest entry of the wanted change."""
        return max(((got[n] - want[n]).abs().max() / want[n].abs().max().clamp(min=1e-30)).item() for n in want)

    mean = {n: 0.5 * a[n] + 0.5 * b[n] for n in a}
    check("cat_half_equals_weighted_sum", relative(arms.delta(half), mean), 1e-5)
    check("A_half_equals_half_of_A", relative(arms.delta("A_half"), {n: 0.5 * a[n] for n in a}), 1e-5)
    check("B_half_equals_half_of_B", relative(arms.delta("B_half"), {n: 0.5 * b[n] for n in b}), 1e-5)
    linear = arms.delta("linear")
    distance = sum((linear[n] - mean[n]).pow(2).sum() for n in mean).sqrt() / sum(m.pow(2).sum() for m in mean.values()).sqrt()
    check("linear_differs_from_weighted_sum", distance.item(), 1e-2, above=True)

    before = {k: v.clone() for k, v in net.state_dict().items() if "lora_" not in k}
    with arms.active("ties"), arms.active("dare_0"):
        pass
    after = net.state_dict()
    check("base_weights_changed_by_dense_merges", sum(not torch.equal(v, after[k]) for k, v in before.items()), 0)

    # Uncached, because cached features are fed in single precision.
    plain = Runner(arms.cfg, arms.model, arms.processor, use_cache=False)
    items = [plain.load(r) for r in records]
    for i in items:
        i["pixels"] = i["pixels"].double()
    net.double()
    try:
        def outputs(state):
            logits, boxes = [], []
            for i in items:  # one at a time, to save memory
                with torch.no_grad(), arms.active(state):
                    out = plain.forward(net, [dict(i)], prompt)
                logits.append(out.logits)
                boxes.append(out.pred_boxes)
            return torch.cat(logits), torch.cat(boxes)

        out = {s: outputs(s) for s in ("both", "merge_1", "check_1_0", "A", "base")}
    finally:
        net.float()

    def gap(x, y):
        return max(_gap(p, q) for p, q in zip(out[x], out[y], strict=True))

    check("cat_1_1_matches_both_active", gap("merge_1", "both"), tolerance)
    check("cat_1_0_matches_A", gap("check_1_0", "A"), tolerance)
    check("adapters_change_the_output", gap("merge_1", "base"), 10 * tolerance, above=True)
    after = net.state_dict()
    check("base_weights_changed_by_checks", sum(not torch.equal(v, after[k]) for k, v in before.items()), 0)
    arms.runner = runner
    return result


def gate3_path(cfg, grouping, seed):
    return Path(cfg.paths.output) / "gates" / f"gate3_{run_name(grouping, seed)}.json"


def adapter_paths(cfg, grouping, seed):
    """{A, B, joint: folder} of a run whose training is complete."""
    folder = run_dir(cfg, grouping, seed)
    missing = [n for n in ADAPTERS if not (folder / n / "result.json").exists()]
    if missing:
        raise FileNotFoundError(f"adapters {missing} of {folder.name} are not trained: run `mergedet train` first")
    return {n: folder / n / "final" for n in ADAPTERS}


def adapters_hash(cfg, grouping, seed):
    """Hash of the trained weights themselves."""
    return {n: sha((p / "adapter_model.safetensors").read_bytes()) for n, p in adapter_paths(cfg, grouping, seed).items()}


def merge(cfg, grouping, seed):
    """Run gate 3 and save the exact merges as ordinary PEFT adapters."""
    path = gate3_path(cfg, grouping, seed)
    settings = {"adapters": adapters_hash(cfg, grouping, seed), "merge": cfg.merge}
    if completed(path, settings):
        return
    arms = Arms(cfg, adapter_paths(cfg, grouping, seed), seed)
    prompt = Prompt(sum(group_names(cfg, grouping), []), arms.tokenizer)
    checks = merge_checks(arms, Prepared(cfg).eval_set(grouping, "val", "mixed")[:2], prompt)
    for name, c in checks.items():
        log.info("%-40s %.3g (limit %g) %s", name, c["value"], c["limit"], "ok" if c["passed"] else "FAILED")
    # Folders merged/merge_0p5 and merged/merge_1.
    arms.net.save_pretrained(run_dir(cfg, grouping, seed) / "merged", selected_adapters=[peft_name("merge_0.5"), "merge_1"], save_embedding_layers=False)
    write_gate(cfg, path, all(c["passed"] for c in checks.values()), settings, checks=checks)
