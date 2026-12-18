"""
blind.py - BlindTwin: the twin as the judges' test suite lets a script see it.

The harness hands this to a problem script instead of the plain client.  It behaves exactly like afm_client.Twin, but
  * hides every Parameter (sample, tip and lever: the probe is recognised from the resonance Auto Tune finds),
  * refuses to change Parameters (sample, tip, lever),
  * refuses the simulation-only channels Truth, MaxForce, MinForce and NormMean, and removes them from scan lines,
  * refuses file downloads (images.h5 contains Truth).
If a script accidentally depends on hidden information, it fails loudly in testing instead of quietly at judging.
"""
import copy
import re

from afm_client import Twin, TwinError

HIDDEN_CHANNELS = {"Truth", "MaxForce", "MinForce", "NormMean"}
VISIBLE_PARAMS = set()


class BlindTwin(Twin):
    """A Twin that only shows what a script may use at evaluation."""

    def _call(self, method, path, json=None, params=None, timeout=None, raw=False):
        # 1. Things a script may not do at all
        if path.startswith("/api/settings/reset"):
            raise TwinError("BlindTwin: resetting Parameters is not allowed (it would change the judges' sample/tip)")
        if "/files/" in path or path.endswith("/download") or path.endswith("/download-link"):
            raise TwinError("BlindTwin: downloads are not allowed (they contain Truth)")
        if json and isinstance(json, dict):
            p = json.get("params") or (json.get("settings") or {}).get("params")
            if p:
                raise TwinError(f"BlindTwin: changing Parameters {sorted(p)} is not allowed")
            scan = json.get("scan") or (json.get("settings") or {}).get("scan") or {}
            if "scan_size" in scan:
                raise TwinError("BlindTwin: the judges choose the scan size")
        if re.search(r"/api/runs/[^/]+/image$", path) and params and params.get("channel") in HIDDEN_CHANNELS:
            raise TwinError(f"BlindTwin: channel {params.get('channel')} is not available at evaluation")
        if re.search(r"/api/runs/[^/]+/lines$", path) and params:
            asked = [c for c in (params.get("channels") or "").split(",") if c]
            if any(c in HIDDEN_CHANNELS for c in asked):
                raise TwinError(f"BlindTwin: channels {sorted(HIDDEN_CHANNELS & set(asked))} are not available")

        r = super()._call(method, path, json=json, params=params, timeout=timeout, raw=raw)
        if raw:
            return r

        # 2. Filter what comes back
        if path == "/api/settings" and method == "GET":
            r = copy.deepcopy(r)
            prm = r.get("settings", {}).get("params", {})
            r["settings"]["params"] = {k: v for k, v in prm.items() if k in VISIBLE_PARAMS}
        elif re.search(r"/api/runs/[^/]+/lines$", path):
            for item in r.get("items", []):
                for c in HIDDEN_CHANNELS:
                    item.get("data", {}).pop(c, None)
        elif path == "/api/tune":
            r = copy.deepcopy(r)
            s = r.get("settings") or {}
            if isinstance(s, dict) and "params" in s:
                s["params"] = {k: v for k, v in s["params"].items() if k in VISIBLE_PARAMS}
        return r

    def reset_parameters(self):
        raise TwinError("BlindTwin: resetting Parameters is not allowed")
