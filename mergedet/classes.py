"""DIOR class names. Everything inside the code uses the canonical names below."""
import re

DIOR_CLASSES = [
    "airplane", "airport", "baseball field", "basketball court", "bridge", "chimney", "dam",
    "expressway service area", "expressway toll station", "golf course", "ground track field",
    "harbor", "overpass", "ship", "stadium", "storage tank", "tennis court", "train station",
    "vehicle", "windmill",
]
_ALIASES = {"golffield": "golf course", "harbour": "harbor"}
_LOOKUP = {re.sub(r"[^a-z]", "", n): n for n in DIOR_CLASSES} | _ALIASES


def canonical(name):
    """Map any DIOR spelling ("Expressway-toll-station", "golffield") to the canonical name."""
    key = re.sub(r"[\s_-]", "", name.strip().lower())
    if key not in _LOOKUP:
        raise ValueError(f"unknown DIOR class name {name!r}")
    return _LOOKUP[key]


def unused_classes(a_names, b_names):
    """The 12 classes outside a grouping."""
    return [n for n in DIOR_CLASSES if n not in a_names and n not in b_names]
