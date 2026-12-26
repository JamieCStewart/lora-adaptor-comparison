"""Grounding DINO: loading, LoRA, prompts, class scoring and loss."""
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    BertTokenizer,
    GroundingDinoConfig,
    GroundingDinoForObjectDetection,
    GroundingDinoImageProcessor,
)
from transformers.loss.loss_grounding_dino import GroundingDinoHungarianMatcher, GroundingDinoImageLoss
from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps, build_text_mask

from mergedet.classes import DIOR_CLASSES
from mergedet.utils import free_memory, log


# --- loading -------------------------------------------------------------------------------------
def load_model(cfg):
    """(frozen model in eval mode, tokenizer, image processor). Frees models used before."""
    free_memory()
    if cfg.model.name == "tiny-random":
        model, tokenizer, processor = tiny_model(), tiny_tokenizer(), GroundingDinoImageProcessor()
    else:
        kw = {"revision": cfg.model.revision}
        model = load_checked(cfg.model.name, **kw)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, **kw)
        processor = AutoImageProcessor.from_pretrained(cfg.model.name, **kw)
    prepare_model(model)
    if cfg.train.gradient_checkpointing:
        enable_checkpointing(model)
    return model, tokenizer, processor


def load_checked(name, **kw):
    """from_pretrained that refuses to leave any weight at its random initial value."""
    model, info = GroundingDinoForObjectDetection.from_pretrained(
        name, dtype=torch.float32, output_loading_info=True, **kw)
    state = model.state_dict()
    missing = set(info["missing_keys"])
    loaded = {t.data_ptr() for k, t in state.items() if k not in missing}
    # A missing name is fine only if it shares its storage with a weight that was loaded.
    missing = sorted(k for k in missing if k not in state or state[k].data_ptr() not in loaded)
    problems = {"missing": missing, "mismatched": list(info["mismatched_keys"]), "errors": list(info["error_msgs"])}
    if any(problems.values()):
        raise RuntimeError(f"pretrained weights did not load completely: {problems}")
    if info["unexpected_keys"]:
        log.warning("unused weights in the checkpoint: %s", sorted(info["unexpected_keys"]))
    return model


def prepare_model(model):
    # Eval mode for good: the frozen model has dropout and stochastic depth, which would add noise the
    # spec rules out (dropout 0) and make cached backbone outputs wrong.
    model.eval().requires_grad_(False)

    # PEFT asks for the input embeddings, which this model class does not implement.
    def embeddings():
        return model.model.text_backbone.embeddings.word_embeddings
    model.get_input_embeddings = model.model.get_input_embeddings = embeddings


def enable_checkpointing(model):
    """Recompute encoder layers in the backward pass. The library offers no switch for this model."""
    def wrap(forward):
        def run(*args, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(forward, *args, use_reentrant=False, **kwargs)
            return forward(*args, **kwargs)
        return run
    for layer in model.model.encoder.layers:
        layer.forward = wrap(layer.forward)


# --- tiny model for CPU tests --------------------------------------------------------------------
def tiny_model(seed=0):
    config = GroundingDinoConfig(
        backbone_config={"model_type": "swin", "embed_dim": 16, "depths": [1, 1, 1, 1], "num_heads": [1, 2, 4, 8],
                         "window_size": 4, "out_indices": [2, 3, 4]},
        text_config={"model_type": "bert", "vocab_size": 1200, "hidden_size": 32, "num_hidden_layers": 1,
                     "num_attention_heads": 2, "intermediate_size": 64},
        d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=64, decoder_ffn_dim=64, num_queries=40)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return GroundingDinoForObjectDetection(config)


def tiny_tokenizer():
    """BERT tokenizer with a tiny vocabulary. Special ids match BERT's, which the model hard-codes."""
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

    vocab = [f"[unused{i}]" for i in range(1200)]
    for i, t in {0: "[PAD]", 100: "[UNK]", 101: "[CLS]", 102: "[SEP]", 103: "[MASK]", 1012: ".", 1029: "?"}.items():
        vocab[i] = t
    words = " ".join(DIOR_CLASSES + FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"][1:]).lower().split()
    # Split a few words into pieces, as the real vocabulary does.
    pieces = {"overpass": ["over", "##pass"], "windmill": ["wind", "##mill"], "expressway": ["express", "##way"]}
    tokens = dict.fromkeys(p for w in words if w != "n/a" for p in pieces.get(w, [w]))
    vocab[200:200 + len(tokens)] = tokens
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "vocab.txt"
        path.write_text("\n".join(vocab))
        return BertTokenizer.from_pretrained(d)


# --- LoRA ----------------------------------------------------------------------------------------
def lora_targets(model):
    """Every linear layer in the encoder. Call once, before the first adapter is added."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.startswith("model.encoder.layers.")]
    if not names or any("lora_" in n or "base_layer" in n for n in names):
        raise RuntimeError("build the LoRA target list on the bare model, before adding adapters")
    return names


def add_adapter(net, name, rank, targets, seed):
    """Add a fresh adapter (alpha = rank, dropout 0) to a bare model or a PeftModel. Returns the PeftModel."""
    config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none", target_modules=list(targets))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if hasattr(net, "peft_config"):
            net.add_adapter(name, config)
        else:
            net = get_peft_model(net, config, adapter_name=name)
    check_adapter(net, name, targets)
    return net


def check_adapter(net, name, targets):
    found = {n for n, m in net.base_model.model.named_modules() if name in getattr(m, "lora_A", {})}
    if found != set(targets):
        raise RuntimeError(f"adapter {name} sits on the wrong layers: {sorted(found ^ set(targets))[:5]}")


# --- prompts and class scores --------------------------------------------------------------------
class Prompt:
    """Class names as one text, "ship . train station .", and which tokens belong to which class."""

    def __init__(self, names, tokenizer, max_len=256):
        self.names = list(names)
        self.text = " . ".join(names) + " ."
        ids, spans = [tokenizer.cls_token_id], []
        dot = tokenizer.convert_tokens_to_ids(".")
        for name in names:
            tokens = tokenizer(name, add_special_tokens=False)["input_ids"]
            if not tokens or tokenizer.unk_token_id in tokens or dot in tokens:
                raise ValueError(f"class name {name!r} does not tokenize cleanly")
            spans.append(range(len(ids), len(ids) + len(tokens)))
            ids += [*tokens, dot]
        ids.append(tokenizer.sep_token_id)
        if ids != tokenizer(self.text)["input_ids"]:
            raise RuntimeError(f"token positions do not match the tokenized prompt {self.text!r}")
        if len(ids) > max_len:
            raise ValueError(f"prompt has {len(ids)} tokens; the model reads {max_len}")
        self.input_ids = torch.tensor([ids])
        # Row c averages the scores of the tokens of class c.
        self.token_weights = torch.zeros(len(names), max_len)
        for c, span in enumerate(spans):
            self.token_weights[c, list(span)] = 1 / len(span)

    def class_scores(self, logits):
        """(..., queries, tokens) logits to (..., queries, classes) probabilities."""
        return logits.sigmoid() @ self.token_weights.to(logits.device).T


@torch.no_grad()
def decode(outputs, prompt, sizes, top_k, groups=None):
    """Top query-class pairs of each image, without a score threshold.

    With `groups` (lists of class indices), keeps top_k pairs per group, so that the top_k of any one group
    can be rebuilt later. Returns one (class index, score, xyxy pixel box) tuple of arrays per image.
    """
    scores = prompt.class_scores(outputs.logits)
    cx, cy, w, h = outputs.pred_boxes.unbind(-1)
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    out = []
    for s, b, (width, height) in zip(scores, boxes, sizes, strict=True):
        cls, val, box = [], [], []
        for g in groups or [range(len(prompt.names))]:
            g = torch.tensor(list(g), device=s.device)
            flat = s[:, g].flatten()
            v, i = flat.topk(min(top_k, len(flat)))
            cls.append(g[i % len(g)])
            val.append(v)
            box.append(b[i // len(g)])
        scale = torch.tensor([width, height, width, height], device=b.device, dtype=b.dtype)
        out.append((torch.cat(cls).cpu().numpy(), torch.cat(val).cpu().numpy(), (torch.cat(box) * scale).cpu().numpy()))
    return out


# --- loss ----------------------------------------------------------------------------------------
def make_labels(records, prompt, device):
    """Boxes of the prompted classes only, as normalised (cx, cy, w, h)."""
    out = []
    for r in records:
        objects = [o for o in r["objects"] if o[0] in prompt.names]
        box = torch.tensor([o[1:5] for o in objects], dtype=torch.float32, device=device).reshape(-1, 4)
        box = box / torch.tensor([r["width"], r["height"]] * 2, device=device)
        out.append({"class_labels": torch.tensor([prompt.names.index(o[0]) for o in objects], device=device,
                                                 dtype=torch.long),
                    "boxes": torch.cat([(box[:, :2] + box[:, 2:]) / 2, box[:, 2:] - box[:, :2]], 1)})
    return out


def detection_loss(outputs, labels, config, encoder_loss=True):
    """Weighted sum of the decoder losses, plus the encoder proposal loss. Normalised by the local box count.

    The library's own "_enc" terms are dropped: it computes them from the static query embeddings and detached
    boxes, so they are constants that send no gradient to the encoder. The proposal loss here follows the
    original Grounding DINO: the selected encoder proposals are matched and scored like a decoder layer.
    """
    weights = {"loss_ce": 2.0, "loss_bbox": config.bbox_loss_coefficient, "loss_giou": config.giou_loss_coefficient}

    def total(losses):
        return sum(weights["_".join(k.split("_")[:2])] * v for k, v in losses.items() if k.startswith("loss_"))

    loss = total({k: v for k, v in outputs.loss_dict.items() if "_enc" not in k})
    if encoder_loss:
        logits, boxes = outputs.enc_outputs_class, outputs.enc_outputs_coord_logits
        top = logits.max(-1)[0].topk(config.num_queries, dim=1)[1].unsqueeze(-1)
        logits = logits.gather(1, top.expand(-1, -1, logits.shape[-1]))
        proposals = {
            "logits": logits, "pred_boxes": boxes.gather(1, top.expand(-1, -1, 4)).sigmoid(),
            "label_maps": build_label_maps(logits, outputs.input_ids),
            "text_mask": build_text_mask(logits, torch.ones_like(outputs.input_ids)),
        }
        matcher = GroundingDinoHungarianMatcher(config.class_cost, config.bbox_cost, config.giou_cost)
        loss = loss + total(GroundingDinoImageLoss(matcher, config.focal_alpha, ["labels", "boxes"])(proposals, labels))
    return loss
