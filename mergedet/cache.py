"""Runs the model on images, optionally caching the frozen image and text backbone outputs on disk.

Entries are float16 and keyed by backbone weights, image bytes and preprocessing. Results are the same on a hit
and on a miss, because a miss is also read back from its float16 copy.
"""
import hashlib
import io
import itertools
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers.modeling_outputs import BaseModelOutput

from mergedet.utils import log, sha


def weights_hash(module):
    h = hashlib.sha256()
    for name, t in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def prefetch(fn, items, ahead=8, workers=4):
    """map() on threads, in order, at most `ahead` results waiting."""
    items = iter(items)
    with ThreadPoolExecutor(workers) as pool:
        waiting = deque(pool.submit(fn, i) for i in itertools.islice(items, ahead))
        try:
            while waiting:
                yield waiting.popleft().result()
                waiting.extend(pool.submit(fn, i) for i in itertools.islice(items, 1))
        finally:
            for f in waiting:
                f.cancel()


class Runner:
    """`load` an image on any thread, then `forward` a batch of loaded images."""

    dtype = np.float16

    def __init__(self, cfg, model, processor, use_cache=None):
        self.cfg, self.processor, self.device = cfg, processor, next(model.parameters()).device
        self.cached = cfg.cache.enabled if use_cache is None else use_cache
        self.conv, self.text = model.model.backbone.conv_encoder, model.model.text_backbone
        # The library's own forwards, even if another Runner has replaced them.
        self._conv_forward = type(self.conv).forward.__get__(self.conv)
        self._text_forward = type(self.text).forward.__get__(self.text)
        self._features, self._text_memory = None, {}
        self.full = False
        if self.cached:
            self.root = Path(cfg.paths.cache)
            self.image_dir, self.text_dir = (self.root / weights_hash(m) for m in (self.conv, self.text))
            for d in (self.image_dir, self.text_dir):
                d.mkdir(parents=True, exist_ok=True)
            self.bytes = sum(p.stat().st_size for p in self.root.rglob("*.npz"))

    # --- images
    def _size(self, kind):
        if kind == "coco":
            return dict(zip(("shortest_edge", "longest_edge"), self.cfg.model.coco_size, strict=True))
        return {"height": self.cfg.model.image_size, "width": self.cfg.model.image_size}

    def _key(self, data, kind):
        p = self.processor
        how = [self._size(kind), type(p).__name__, int(p.resample), p.image_mean, p.image_std, p.rescale_factor]
        return self.image_dir / f"{sha(data)}_{sha(json.loads(json.dumps(how, default=list)))}.npz"

    def load(self, record, kind="dior"):
        """Pixels, or cached features. Safe to call on a thread."""
        data = Path(record["path"]).read_bytes()
        path = self._key(data, kind) if self.cached else None
        if path is not None and path.exists():
            with np.load(path) as z:
                return {"features": [torch.from_numpy(z[k]) for k in sorted(z.files) if k != "hw"], "hw": tuple(z["hw"])}
        img = Image.open(io.BytesIO(data)).convert("RGB")
        pixels = self.processor(images=[img], size=self._size(kind), return_tensors="pt")["pixel_values"][0]
        return {"pixels": pixels, "hw": tuple(pixels.shape[-2:]), "path": path}

    def _store(self, path, arrays):
        if self.full:
            return
        size = sum(a.nbytes for a in arrays.values())
        if self.bytes + size > self.cfg.cache.max_gb * 1e9:
            log.warning("cache reached cache.max_gb=%s; not adding more", self.cfg.cache.max_gb)
            self.full = True
            return
        tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
        self.bytes += size

    def _half(self, tensors):
        arrays = [t.detach().cpu().numpy().astype(self.dtype) for t in tensors]
        if not all(np.isfinite(a).all() for a in arrays):
            raise FloatingPointError("backbone output does not fit in half precision")
        return arrays

    @torch.no_grad()
    def _fill(self, item):
        pixels = item.pop("pixels").to(self.device)[None]
        maps = self._conv_forward(pixels, torch.ones_like(pixels[:, 0], dtype=torch.long))
        arrays = self._half([m[0] for m, _ in maps])
        self._store(item["path"], {f"f{i}": a for i, a in enumerate(arrays)} | {"hw": np.array(item["hw"])})
        item["features"] = [torch.from_numpy(a) for a in arrays]

    # --- replacements for the two backbones' forward
    def _run_conv(self, pixel_values, pixel_mask):
        if self._features is None:
            return self._conv_forward(pixel_values, pixel_mask)
        # Images in a batch have equal size, so nothing is padded and every mask is all ones.
        return [(f, torch.ones(f.shape[0], *f.shape[2:], dtype=torch.bool, device=f.device)) for f in self._features]

    def _run_text(self, input_ids, attention_mask, token_type_ids, position_ids, **kw):
        if not self.cached:
            return self._text_forward(input_ids, attention_mask, token_type_ids, position_ids, **kw)
        if (input_ids != input_ids[:1]).any():
            raise ValueError("the text cache expects one prompt per batch")
        key = sha(input_ids[0].tolist())
        if key not in self._text_memory:
            path = self.text_dir / f"text_{key}.npz"
            if path.exists():
                with np.load(path) as z:
                    array = z["h"]
            else:
                with torch.no_grad():
                    out = self._text_forward(input_ids[:1], attention_mask[:1], token_type_ids[:1], position_ids[:1], **kw)
                array = self._half([out.last_hidden_state])[0]
                self._store(path, {"h": array})
            self._text_memory[key] = torch.from_numpy(array).to(self.device).float()
        return BaseModelOutput(last_hidden_state=self._text_memory[key].expand(len(input_ids), -1, -1))

    # --- the model
    def forward(self, net, items, prompt, labels=None):
        """Outputs of `net` (bare model or PeftModel) for loaded images of equal size."""
        if len({i["hw"] for i in items}) != 1:
            raise ValueError("images in a batch must have equal size")
        if self.cached:
            for i in items:
                if "pixels" in i:
                    self._fill(i)
            self._features = [torch.stack(f).to(self.device).float() for f in zip(*(i["features"] for i in items), strict=True)]
            h, w = (int(x) for x in items[0]["hw"])
            pixels = torch.zeros(1, device=self.device).expand(len(items), 3, h, w)  # only its shape is read
        else:
            pixels = torch.stack([i["pixels"] for i in items]).to(self.device)
        # Installed on every call, so that two Runners can share one model.
        self.conv.forward, self.text.forward = self._run_conv, self._run_text
        try:
            return net(pixel_values=pixels, input_ids=prompt.input_ids.to(self.device).expand(len(items), -1), labels=labels)
        finally:
            self._features = None
