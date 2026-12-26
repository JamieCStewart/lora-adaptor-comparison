import shutil

import pytest
import torch
from peft import PeftModel

from mergedet.config import group_names
from mergedet.data import Prepared, prepare
from mergedet.merging import Arms, adapter_paths, dare, gate3_path, merge, merge_checks, peft_name, ties
from mergedet.model import Prompt, load_model
from mergedet.train import ADAPTERS, run_dir
from mergedet.utils import read_json


@pytest.fixture
def arms(trained):
    return Arms(trained, adapter_paths(trained, 1, 0))


def eight(arms):
    return Prompt(sum(group_names(arms.cfg, 1), []), arms.tokenizer)


def logits(arms, state, records):
    with torch.no_grad(), arms.active(state) as net:
        return arms.runner.forward(net, [arms.runner.load(r) for r in records], eight(arms)).logits


def test_merge_identities(arms):
    records = Prepared(arms.cfg).eval_set(1, "val", "mixed")
    checks = merge_checks(arms, records, eight(arms))
    assert {"cat_1_1_matches_both_active", "cat_1_0_matches_A", "cat_half_equals_weighted_sum",
            "linear_differs_from_weighted_sum", "base_weights_changed_by_dense_merges"} <= checks.keys()
    assert all(c["passed"] for c in checks.values()), checks
    assert next(arms.net.parameters()).dtype == torch.float32


def test_merge_checks_catch_a_wrong_merge(arms):
    arms.ensure("merge_0.5")
    arms.ensure("merge_1")
    layer = next(iter(arms.layers().values()))
    layer.lora_B["merge_0p5"].weight.data *= 1.01
    layer.lora_B["merge_1"].weight.data *= 1.5
    checks = merge_checks(arms, Prepared(arms.cfg).eval_set(1, "val", "mixed")[:1], eight(arms))
    assert not checks["cat_half_equals_weighted_sum"]["passed"] and not checks["cat_1_1_matches_both_active"]["passed"]


def test_trained_weights_survive_loading(arms):
    """PEFT silently zeroes lora_B for an adapter named "A" or "B"; our internal names avoid that."""
    for name in ADAPTERS:
        assert all(d.abs().max() > 0 for d in arms.delta(name).values()), name


def test_incomplete_adapter_is_refused(trained, tmp_path):
    from safetensors.torch import load_file, save_file

    shutil.copytree(run_dir(trained, 1, 0) / "A/final", tmp_path / "A")
    weights = load_file(tmp_path / "A/adapter_model.safetensors")
    weights.pop(next(k for k in weights if "lora_B" in k))
    save_file(weights, tmp_path / "A/adapter_model.safetensors")
    with pytest.raises(RuntimeError, match="did not load completely"), pytest.warns(UserWarning, match="missing"):
        Arms(trained, {"A": tmp_path / "A"})


def test_ranks(arms):
    for state, r in (("merge_0.5", 32), ("A_half", 16), ("linear", 16), ("joint", 32)):
        if state != "joint":
            arms.ensure(state)
        assert {m.r[peft_name(state)] for m in arms.layers().values()} == {r}


def test_every_state_differs_and_base_is_restored(arms):
    records = Prepared(arms.cfg).eval_set(1, "val", "mixed")[:1]
    base = logits(arms, "base", records)
    states = ["A", "B", "joint", "merge_0.5", "merge_1", "A_half", "B_half", "linear", "ties", "dare_0", "dare_1"]
    seen = [base]
    for s in states:
        out = logits(arms, s, records)
        assert not any(torch.equal(out, x) for x in seen), s
        seen.append(out)
    assert torch.equal(logits(arms, "base", records), base)
    assert torch.equal(logits(arms, "dare_0", records), seen[1 + states.index("dare_0")])


def test_base_state_equals_the_bare_model(arms):
    records = Prepared(arms.cfg).eval_set(1, "val", "mixed")[:1]
    got = logits(arms, "base", records)
    bare = load_model(arms.cfg)[0]
    arms.runner.conv.forward, arms.runner.text.forward = arms.runner._conv_forward, arms.runner._text_forward
    from mergedet.cache import Runner

    runner = Runner(arms.cfg, bare, arms.processor)
    with torch.no_grad():
        want = runner.forward(bare, [runner.load(records[0])], eight(arms)).logits
    assert torch.equal(got, want)


def test_dense_restores_after_an_error(arms):
    before = {n: m.base_layer.weight.clone() for n, m in arms.layers().items()}
    with pytest.raises(KeyError), arms.active("ties"):
        assert any(not torch.equal(before[n], m.base_layer.weight) for n, m in arms.layers().items())
        raise KeyError
    assert all(torch.equal(before[n], m.base_layer.weight) for n, m in arms.layers().items())


def test_ties_by_hand():
    a = torch.tensor([[4.0, -3.0, 0.1, 2.0]])
    b = torch.tensor([[2.0, 5.0, 0.2, -0.1]])
    # Keep the top half of each: a -> [4, -3, 0, 0], b -> [2, 5, 0, 0].
    # Entry 0 agrees: mean 3. Entry 1: the sum is positive, so only b counts: 5. The rest were trimmed.
    assert torch.allclose(ties(a, b, density=0.5), torch.tensor([[3.0, 5.0, 0.0, 0.0]]))
    # Keep three: a -> [4, -3, 0, 2], b -> [2, 5, .2, 0]. An entry kept by one specialist keeps full strength.
    assert torch.allclose(ties(a, b, density=0.75), torch.tensor([[3.0, 5.0, 0.2, 2.0]]))


def test_dare_by_hand():
    a, b = torch.full((400, 400), 2.0), torch.full((400, 400), 6.0)
    out = dare(a, b, torch.Generator().manual_seed(0), drop=0.5)
    # Each entry is 0.5*2*2 or 0, plus 0.5*6*2 or 0. The mean stays 0.5*2 + 0.5*6 = 4.
    assert set(out.unique().tolist()) == {0.0, 2.0, 6.0, 8.0}
    assert out.mean().item() == pytest.approx(4, abs=0.05)
    assert torch.equal(dare(a, b, torch.Generator(), drop=0.0), torch.full((400, 400), 4.0))


def test_merge_command_writes_gate3_and_reusable_adapters(trained):
    merge(trained, 1, 0)
    assert read_json(gate3_path(trained, 1, 0))["passed"]
    model = load_model(trained)[0]
    net = PeftModel.from_pretrained(model, run_dir(trained, 1, 0) / "merged/merge_0p5", adapter_name="m")
    arms = Arms(trained, adapter_paths(trained, 1, 0))
    arms.ensure("merge_0.5")
    want = arms.delta("merge_0.5")
    got = {n: m.lora_B["m"].weight @ m.lora_A["m"].weight * m.scaling["m"]
           for n, m in net.base_model.model.named_modules() if hasattr(m, "lora_A")}
    assert got.keys() == want.keys() and all(torch.allclose(got[n], want[n]) for n in want)


def test_merge_needs_trained_adapters(make_cfg):
    cfg = make_cfg()
    prepare(cfg)
    with pytest.raises(FileNotFoundError, match="train"):
        merge(cfg, 1, 0)
