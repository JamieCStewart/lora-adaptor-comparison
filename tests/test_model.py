import copy

import numpy as np
import pytest
import torch

from mergedet.cache import Runner, prefetch
from mergedet.config import group_names
from mergedet.data import Prepared, prepare
from mergedet.model import (
    Prompt,
    add_adapter,
    decode,
    detection_loss,
    load_checked,
    load_model,
    lora_targets,
    make_labels,
    tiny_model,
    tiny_tokenizer,
)


@pytest.fixture
def setup(make_cfg):
    cfg = make_cfg()
    prepare(cfg)
    model, tokenizer, processor = load_model(cfg)
    records = Prepared(cfg).train(1, "A")[:4]
    return cfg, model, tokenizer, processor, records


def loss_of(cfg, net, runner, records, prompt, **kw):
    net.config.auxiliary_loss = True
    labels = make_labels(records, prompt, "cpu")
    out = runner.forward(net, [runner.load(r) for r in records], prompt, labels)
    return detection_loss(out, labels, net.config, **kw), out


# --- loading
def test_missing_weights_fail_loudly(tmp_path):
    from safetensors.torch import load_file, save_file

    model = tiny_model()
    model.save_pretrained(tmp_path)
    loaded = load_checked(tmp_path)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True))
    weights = load_file(tmp_path / "model.safetensors")
    key = "model.encoder.layers.0.deformable_layer.fc1.weight"
    weights.pop(key)
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="fc1.weight"):
        load_checked(tmp_path)


def test_model_is_frozen_and_deterministic(setup):
    _, model, *_ = setup
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(tiny_model().parameters(), tiny_model().parameters(), strict=True))


# --- LoRA
def test_lora_targets_are_encoder_layers_only(setup):
    _, model, *_ = setup
    targets = lora_targets(model)
    assert targets and all(t.startswith("model.encoder.layers.") for t in targets)
    assert "model.encoder_output_bbox_embed.layers.0" in dict(model.named_modules())
    net = add_adapter(model, "A", 4, targets, seed=0)
    with pytest.raises(RuntimeError, match="bare model"):
        lora_targets(model)
    add_adapter(net, "joint", 8, targets, seed=0)
    ranks = {n: m.r for n, m in net.base_model.model.named_modules() if hasattr(m, "lora_A") and "joint" in m.lora_A}
    assert set(ranks) == set(targets) and all(r == {"A": 4, "joint": 8} for r in ranks.values())


def test_only_lora_encoder_parameters_get_gradients(setup):
    cfg, model, tokenizer, processor, records = setup
    net = add_adapter(model, "A", 4, lora_targets(model), seed=0)
    prompt = Prompt(group_names(cfg, 1)[0], tokenizer)
    # lora_B starts at zero, which blocks lora_A's gradient, so move it first.
    for n, p in net.named_parameters():
        if "lora_B" in n:
            p.data.normal_(std=0.01, generator=torch.Generator().manual_seed(0))
    loss, _ = loss_of(cfg, net, Runner(cfg, model, processor), records, prompt)
    loss.backward()
    got = {n for n, p in net.named_parameters() if p.grad is not None}
    want = {n for n, p in net.named_parameters() if p.requires_grad}
    assert got and got == want
    assert all("lora_" in n and ".model.encoder.layers." in n for n in got)
    zero = [n for n, p in net.named_parameters() if p.grad is not None and not p.grad.abs().sum() > 0]
    assert not zero


def test_tiny_model_overfits_four_images(setup):
    cfg, model, tokenizer, processor, records = setup
    net = add_adapter(model, "A", 8, lora_targets(model), seed=0)
    prompt, runner = Prompt(group_names(cfg, 1)[0], tokenizer), Runner(cfg, model, processor)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(60):
        loss, _ = loss_of(cfg, net, runner, records, prompt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5]), losses


def test_library_encoder_loss_is_constant_and_ours_is_not(setup):
    """The reason detection_loss replaces the library's `_enc` terms."""
    cfg, model, tokenizer, processor, records = setup
    net = add_adapter(model, "A", 4, lora_targets(model), seed=0)
    prompt = Prompt(group_names(cfg, 1)[0], tokenizer)
    runner = Runner(cfg, model, processor)
    with_enc, out = loss_of(cfg, net, runner, records, prompt)
    assert not any(v.requires_grad for k, v in out.loss_dict.items() if k.endswith("_enc"))
    without, _ = loss_of(cfg, net, runner, records, prompt, encoder_loss=False)
    assert (with_enc - without).requires_grad and with_enc > without
    # Without our term, what is left is the library's total minus its constant terms.
    enc = sum(out.loss_dict[f"loss_{k}_enc"] * w for k, w in (("ce", 2), ("bbox", 5), ("giou", 2)))
    assert torch.isclose(without, out.loss - enc, rtol=1e-5)


def test_gradient_checkpointing_changes_nothing(setup, make_cfg):
    cfg, model, tokenizer, processor, records = setup
    prompt = Prompt(group_names(cfg, 1)[0], tokenizer)
    grads = []
    for c in (cfg, make_cfg("train.gradient_checkpointing=true")):
        m = load_model(c)[0]
        net = add_adapter(m, "A", 4, lora_targets(m), seed=0)
        loss_of(c, net, Runner(c, m, processor), records, prompt)[0].backward()
        grads.append({n: p.grad for n, p in net.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert all(torch.allclose(grads[0][k], grads[1][k], atol=1e-6) for k in grads[0])


# --- prompts and scores
def test_multi_word_names_average_their_tokens():
    tok = tiny_tokenizer()
    p = Prompt(["ship", "train station", "expressway toll station"], tok)
    assert p.text == "ship . train station . expressway toll station ."
    # [CLS] ship . train station . express ##way toll station . [SEP]
    assert [r.nonzero().flatten().tolist() for r in p.token_weights] == [[1], [3, 4], [6, 7, 8, 9]]
    logits = torch.full((1, 1, 256), -torch.inf)
    logits[0, 0, [1, 3, 4]] = torch.logit(torch.tensor([0.9, 0.2, 0.6]))
    logits[0, 0, 6:10] = torch.logit(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    assert torch.allclose(p.class_scores(logits)[0, 0], torch.tensor([0.9, 0.4, 0.25]))


def test_class_map_agrees_with_the_library_label_map(setup):
    from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps

    p = Prompt([*sum(group_names(setup[0], 2), [])], tiny_tokenizer())
    theirs = build_label_maps(torch.zeros(1, 1, 256), p.input_ids)[0]
    assert torch.equal(theirs > 0, p.token_weights > 0)


def test_unknown_word_fails():
    with pytest.raises(ValueError, match="zeppelin"):
        Prompt(["ship", "zeppelin"], tiny_tokenizer())


def test_decode_keeps_top_pairs_per_group():
    from types import SimpleNamespace

    p = Prompt(["ship", "dam", "vehicle"], tiny_tokenizer())
    probs = torch.zeros(1, 2, 256)
    probs[0, :, [1, 3, 5]] = torch.tensor([[0.9, 0.1, 0.3], [0.8, 0.2, 0.7]])
    out = SimpleNamespace(logits=torch.logit(probs), pred_boxes=torch.tensor([[[0.5, 0.5, 0.2, 0.4], [0.25, 0.5, 0.5, 1.0]]]))
    cls, score, box = decode(out, p, [(100, 50)], 2)[0]
    assert cls.tolist() == [0, 0] and np.allclose(score, [0.9, 0.8])
    assert np.allclose(box, [[40, 15, 60, 35], [0, 0, 50, 50]], atol=1e-4)
    cls, score, _ = decode(out, p, [(100, 50)], 2, groups=[[0, 1], [2]])[0]
    assert cls.tolist() == [0, 0, 2, 2] and np.allclose(score, [0.9, 0.8, 0.7, 0.3])


# --- cache
def outputs(cfg, model, processor, records, prompt, **kw):
    runner = Runner(cfg, model, processor, **kw)
    with torch.no_grad():
        return runner.forward(model, [runner.load(r) for r in records], prompt), runner


def proposals(out):
    return out.enc_outputs_class.max(-1)[0].topk(40, dim=1)[1]


def close(a, b, bound):
    keep = a.isfinite()
    return bool((a[keep] - b[keep]).abs().max() <= bound * a[keep].abs().max())


def test_cached_outputs_match_uncached(setup, monkeypatch):
    """Tolerance: half precision rounds each feature by at most 2**-11 (about 5e-4) of its value, and the encoder
    is smooth, so its outputs should move by a similar relative amount. We allow four times that.

    The decoder is not smooth: it takes the 40 best proposals in order, and rounding can swap two nearly tied
    ones, which changes both queries. So the proposal *set* must match on every image, and decoder outputs must
    match within the same bound on every image whose order is unchanged.
    """
    cfg, model, tokenizer, processor, _ = setup
    prep = Prepared(cfg)
    records = list({r["id"]: r for g in (1, 2, 3) for r in prep.train(g, "joint")}.values())
    prompt = Prompt(sum(group_names(cfg, 1), []), tokenizer)
    plain, _ = outputs(cfg, model, processor, records, prompt, use_cache=False)

    # Full-precision features: injection itself changes nothing. Backbone passes on one image round differently
    # from passes on a batch, hence close rather than equal.
    full = copy.deepcopy(cfg)
    full["paths"]["cache"] += "_fp32"
    monkeypatch.setattr(Runner, "dtype", np.float32)
    exact, _ = outputs(full, model, processor, records, prompt, use_cache=True)
    assert close(plain.encoder_last_hidden_state_vision, exact.encoder_last_hidden_state_vision, 1e-5)
    monkeypatch.undo()

    miss, runner = outputs(cfg, model, processor, records, prompt, use_cache=True)
    assert all("features" in runner.load(r) for r in records)
    hit, _ = outputs(cfg, model, processor, records, prompt, use_cache=True)
    assert torch.equal(miss.logits, hit.logits) and torch.equal(miss.pred_boxes, hit.pred_boxes)

    bound = 4 * 2**-11
    assert close(plain.encoder_last_hidden_state_vision, hit.encoder_last_hidden_state_vision, bound)
    assert close(plain.encoder_last_hidden_state_text, hit.encoder_last_hidden_state_text, bound)
    a, b = proposals(plain), proposals(hit)
    assert torch.equal(a.sort(1)[0], b.sort(1)[0])
    same = (a == b).all(1)
    assert same.float().mean() > 0.5
    assert close(plain.logits[same], hit.logits[same], bound) and close(plain.pred_boxes[same], hit.pred_boxes[same], bound)


def test_two_runners_can_share_a_model(setup):
    cfg, model, tokenizer, processor, records = setup
    prompt = Prompt(["ship"], tokenizer)
    cached, plain = Runner(cfg, model, processor, True), Runner(cfg, model, processor, False)
    with torch.no_grad():
        first = [r.forward(model, [r.load(records[0])], prompt).logits for r in (cached, plain)]
        again = [r.forward(model, [r.load(records[0])], prompt).logits for r in (cached, plain)]
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))


def test_cache_key_covers_model_image_and_preprocessing(setup, make_cfg):
    cfg, model, _, processor, records = setup
    data = [open(r["path"], "rb").read() for r in records[:2]]
    base = Runner(cfg, model, processor, True)._key(data[0], "dior")
    others = [Runner(cfg, model, processor, True)._key(data[1], "dior"), Runner(cfg, model, processor, True)._key(data[0], "coco"),
              Runner(make_cfg("model.image_size=96"), model, processor, True)._key(data[0], "dior"),
              Runner(cfg, tiny_model(seed=1), processor, True)._key(data[0], "dior")]
    assert len({base, *others}) == 5


def test_cache_stops_growing_at_its_limit(setup, make_cfg):
    _, model, tokenizer, processor, records = setup
    cfg = make_cfg("cache.max_gb=0")
    prompt = Prompt(["ship"], tokenizer)
    outputs(cfg, model, processor, records, prompt)
    from pathlib import Path

    assert not list(Path(cfg.paths.cache).rglob("*.npz"))


def test_prefetch_keeps_order_and_raises():
    assert list(prefetch(lambda x: x * x, range(30), ahead=3)) == [x * x for x in range(30)]
    with pytest.raises(ZeroDivisionError):
        list(prefetch(lambda x: 1 / x, [1, 0]))
