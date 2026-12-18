"""
learned.py - the numbers learned offline from twin training runs (afmkit/model_params.json), with safe fallbacks.

harness/train_model.py (development only, uses scikit-learn and the simulation-only channels) writes
afmkit/model_params.json.  It holds only plain numbers: force tables, presets per sample x probe, the sample
classifier's centroids, the quality-score coefficients and the #4 tuner's cut-offs.  The scripts read it here.

If the file is missing, unreadable or lacks an entry, every getter returns None (or the default given) and the
caller falls back to the hand-written values in config.py.  So a bad training run can never break a submission:
delete or fix the JSON and the scripts still run.
"""
import json
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_params.json")
_cache = {}


def load(path=PATH):
    """The whole JSON as a dict ({} if missing or broken)."""
    if path in _cache:
        return _cache[path]
    data = {}
    try:
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
    except (OSError, ValueError):
        data = {}
    _cache[path] = data
    return data


def get(*keys, default=None):
    """Nested lookup, e.g. get("presets", "AC240", "stiff/soft", "p1").  Missing anywhere -> default."""
    node = load()
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def reload():
    _cache.clear()
    return load()
