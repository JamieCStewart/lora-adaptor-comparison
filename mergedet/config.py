"""YAML config with inheritance, environment variables and strict overrides."""
import os
import re
from pathlib import Path

import yaml

from mergedet.classes import canonical

_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


class Cfg(dict):
    """A dict whose keys can also be read as attributes."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"no config key {key!r}") from None


def _wrap(x):
    if isinstance(x, dict):
        return Cfg({k: _wrap(v) for k, v in x.items()})
    return [_wrap(v) for v in x] if isinstance(x, list) else x


def _expand(x):
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, str):
        def sub(m):
            value = os.environ.get(m[1]) or m[2]
            if value is None:
                raise ValueError(f"environment variable {m[1]} is not set and has no default")
            return value
        return _VAR.sub(sub, x)
    return x


def _merge(base, override, where=""):
    for key, value in override.items():
        if key not in base:
            raise KeyError(f"unknown config key {where}{key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"config key {where}{key} is a section, not a value")
            _merge(base[key], value, f"{where}{key}.")
        else:
            base[key] = value


def _read(path):
    raw = yaml.safe_load(Path(path).read_text())
    parent = raw.pop("base", None)
    if parent is None:
        return raw
    merged = _read(Path(path).parent / parent)
    _merge(merged, raw)
    return merged


def load_config(path, overrides=()):
    raw = _read(path)
    for item in overrides:
        dotted, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set needs key=value, got {item!r}")
        nested = yaml.safe_load(value)
        for key in reversed(dotted.split(".")):
            nested = {key: nested}
        _merge(raw, nested)
    cfg = _wrap(_expand(raw))
    _validate(cfg)
    return cfg


def _validate(cfg):
    for g, groups in cfg.groupings.items():
        names = [canonical(n) for n in groups.A + groups.B]
        if names != groups.A + groups.B or len(set(names)) != 8:
            raise ValueError(f"grouping {g} must list eight distinct canonical DIOR names, got {names}")


def run_name(grouping, seed):
    return f"g{grouping}_s{seed}"


def group_names(cfg, grouping):
    """(A names, B names) of a grouping."""
    g = cfg.groupings[int(grouping)]
    return list(g.A), list(g.B)
