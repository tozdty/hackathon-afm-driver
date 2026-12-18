"""
faketwin.py - a crude, offline stand-in for the twin, for testing the PLUMBING of the scripts without a key,
without the network and in seconds.

It answers the same HTTP calls as the real server (it plugs in below afm_client.Twin._call), so the scripts, the
client and the harness run unchanged.  Its physics is a cartoon: the height follows the tip-widened surface with a lag
set by gain and scan rate, rings above a critical gain, and the force comes from the twin-calibrated force table.
Numbers from it say NOTHING about the real twin; only the real twin's results count.

    from harness.faketwin import FakeTwin
    twin = FakeTwin(profile="stiff/soft", probe="AC240")
"""
import base64
import copy
import itertools
import re

import numpy as np
from scipy import ndimage

from afm_client import Twin, TwinError
from afmkit import forcemodel

PROBES = {"AC240": dict(k=3.43, f0=60.5e3, Q=120.0, invols=54.51e-9, tip_radius=25e-9),
          "AC160": dict(k=26.0, f0=300e3, Q=450.0, invols=39.24e-9, tip_radius=7e-9),
          "AC55": dict(k=85.0, f0=1.6e6, Q=600.0, invols=20e-9, tip_radius=7e-9)}
_ids = itertools.count(1)


def _b64(a):
    return base64.b64encode(np.asarray(a, np.float32).tobytes()).decode()


class FakeTwin(Twin):
    def __init__(self, profile="stiff/soft", probe="AC240", tip_radius=None, half_angle=20.0, tip_shape="sphere",
                 scan_size=1e-6, points=64, lines=64, seed=0):
        super().__init__("http://fake", key="fake")
        p = PROBES[probe]
        self.rng = np.random.default_rng(seed)
        self.s = dict(
            scan=dict(mode="AC Mode", scan_size=scan_size, points=points, lines=lines, aspect="1:1", scan_angle=0.0,
                      gain=30.0, frame="down", scan_rate=2.0, setpoint_ac=0.2, drive_amp=0.1, drive_freq=p["f0"],
                      phase_offset=0.0),
            params=dict(probe=probe, k=p["k"], f0=p["f0"], Q=p["Q"], tip_radius=tip_radius or p["tip_radius"],
                        half_angle=half_angle, tip_shape=tip_shape, profile=profile, pitch=200e-9, depth=10e-9),
            force={}, tune=dict(t_target=1.0, t_percent=-5))
        self.runs_ = {}

    # ---- the "server" ---------------------------------------------------------------------------------------------
    def _call(self, method, path, json=None, params=None, timeout=None, raw=False):
        json = json or {}
        params = params or {}
        if path == "/api/settings" and method == "GET":
            return {"settings": copy.deepcopy(self.s)}
        if path == "/api/settings" and method == "PUT":
            for part in ("scan", "params", "force", "tune"):
                self.s[part].update(json.get(part) or {})
            return {"settings": copy.deepcopy(self.s)}
        if path == "/api/me":
            return {}
        if path == "/api/tune":
            p = self.s["params"]
            f = np.linspace(p["f0"] * 0.96, p["f0"] * 1.04, 200)
            amp = 1.05 / np.sqrt(1 + (2 * p["Q"] * (f - p["f0"]) / p["f0"]) ** 2)
            ph = 90 + np.degrees(np.arctan(2 * p["Q"] * (f - p["f0"]) / p["f0"]))
            df = p["f0"] * (1 - 0.0014 * 120 / p["Q"])
            self.s["scan"]["drive_freq"] = df
            self.s["scan"]["drive_amp"] = 0.1053
            return {"tune": dict(f=_b64(f), amplitude=_b64(amp), phase=_b64(ph), f0=p["f0"], q=p["Q"],
                                 drive_freq=df), "settings": copy.deepcopy(self.s)}
        if path == "/api/runs" and method == "POST":
            if any(r["status"] in ("queued", "running") for r in self.runs_.values()):
                raise TwinError("409: one run per person at a time (running)")
            st = json.get("settings", {})
            self.s["scan"].update(st.get("scan") or {})
            self.s["params"].update(st.get("params") or {})
            rid = f"fake-{next(_ids)}"
            self.runs_[rid] = self._new_run(rid, json.get("hold", False))
            return {"id": rid}
        if path == "/api/runs" and method == "GET":
            return {"runs": [{"id": k, "status": v["status"]} for k, v in self.runs_.items()]}
        m = re.match(r"/api/runs/([^/]+)(/.*)?$", path)
        if not m:
            raise TwinError(f"404: {path}")
        rid, tail = m.group(1), m.group(2) or ""
        if rid not in self.runs_:
            raise TwinError("404: no such run")
        run = self.runs_[rid]
        if tail == "" and method == "GET":
            return dict(id=rid, status=run["status"], lines_done=len(run["lines"]), holding=run["hold"],
                        lines=run["n_lines"])
        if tail == "" and method == "DELETE":
            del self.runs_[rid]
            return {}
        if tail == "/lines":
            after = int(params.get("after", 0))
            chans = [c for c in (params.get("channels") or "").split(",") if c]
            items = []
            for d in run["lines"][after:]:
                d = dict(d)
                d["data"] = {c: v for c, v in d["data"].items() if not chans or c in chans}
                items.append(d)
            return dict(items=items, units={}, status=run["status"], lines_done=len(run["lines"]))
        if tail == "/next":
            if run["status"] != "running":
                raise TwinError("400: the run has ended")
            self.s["scan"].update(json.get("scan") or {})
            self._scan_line(run)
            return {}
        if tail == "/settings":
            self.s["scan"].update(json.get("scan") or {})
            return {}
        if tail == "/hold":
            run["hold"] = json.get("hold", True)
            while not run["hold"] and run["status"] == "running":
                self._scan_line(run)
            return {}
        if tail == "/stop":
            run["status"] = "stopped"
            return {}
        if tail == "/metrics":
            return {"metrics": self._run_metrics(run)}
        if tail == "/image":
            ch, d = params.get("channel", "Height"), params.get("direction", "Trace")
            img = np.full((run["n_lines"], run["points"]), np.nan)
            for l in run["lines"]:
                img[l["line"]] = np.array(l["data"][ch][d], float)
            return dict(data=_b64(img), lines=run["n_lines"], points=run["points"])
        raise TwinError(f"404: {path}")

    # ---- the cartoon physics ------------------------------------------------------------------------------------
    def _surface(self, n_lines, points):
        sc, p = self.s["scan"], self.s["params"]
        x = np.arange(points) * sc["scan_size"] / points
        y = np.arange(n_lines) * sc["scan_size"] / n_lines
        X, Y = np.meshgrid(x, y)
        prof = p["profile"]
        if prof == "flat":
            z = np.zeros_like(X)
        elif prof == "sinusoidal":
            z = p["depth"] / 2 * np.sin(2 * np.pi * X / p["pitch"])
        elif prof == "TipCheck":
            z = 30e-9 * np.exp(-((X % 250e-9 - 125e-9) ** 2 + (Y % 250e-9 - 125e-9) ** 2) / (2 * (8e-9) ** 2))
        else:
            z = np.where((X % p["pitch"]) < p["pitch"] / 2, p["depth"], 0.0)
        return z + self.rng.normal(0, 0.3e-9, z.shape)

    def _tip(self, dx):
        p = self.s["params"]
        R, th = p["tip_radius"], np.radians(p["half_angle"])
        h = max(2, int(np.ceil(3 * R / dx)))
        u = np.arange(-h, h + 1) * dx
        U, V = np.meshgrid(u, u)
        r = np.hypot(U, V)
        if p["tip_shape"] == "punch":
            z = np.where(r <= R, 0.0, (r - R) / np.tan(th))
        else:
            z = np.where(r <= R * np.cos(th), R - np.sqrt(np.maximum(R ** 2 - r ** 2, 0)),
                         R * (1 - np.sin(th)) + (r - R * np.cos(th)) / np.tan(th))
        return -z  # Villarrubia convention: apex 0, negative elsewhere

    def _new_run(self, rid, hold):
        sc = self.s["scan"]
        n, pts = int(sc["lines"]), int(sc["points"])
        truth = self._surface(n, pts)
        dx = sc["scan_size"] / pts
        tip = self._tip(dx)
        image = ndimage.grey_dilation(truth, structure=tip, mode="nearest") if tip.size > 1 else truth
        run = dict(id=rid, status="running", hold=hold, lines=[], n_lines=n, points=pts, truth=truth, image=image)
        if hold:
            self._scan_line(run)
        else:
            while run["status"] == "running":
                self._scan_line(run)
        return run

    def _scan_line(self, run):
        sc, p = self.s["scan"], self.s["params"]
        i = len(run["lines"])
        row = i  # frame down/up ignored
        ideal = run["image"][row]
        gain, rate = float(sc["gain"]), float(sc["scan_rate"])
        k, Q, invols = p["k"], p["Q"], PROBES[p["probe"]]["invols"]
        a_free = sc["drive_amp"] * 10 * invols
        sp = sc["setpoint_ac"] * invols
        ratio = sp / max(a_free, 1e-12)
        g_ring = 40.0 * (2.0 / rate) ** 0.3
        alpha = float(np.clip(gain / (gain + 40.0 * rate / 2.0), 0.02, 0.98))

        def follow(z):
            out = np.empty_like(z)
            h = z[0]
            for j, v in enumerate(z):
                h = h + alpha * (v - h)
                out[j] = h
            return out

        tr = follow(ideal)
        rt = follow(ideal[::-1])[::-1]
        ring = max(0.0, gain / g_ring - 1.0)
        alt = ring * 3e-9 * (-1) ** np.arange(ideal.size)
        noise = lambda: self.rng.normal(0, 0.15e-9, ideal.size)
        h_t, h_r = tr + alt + noise(), rt - alt + noise()
        err_t = (ideal - tr) * 0.8 + alt * 0.3
        err_r = (ideal - rt) * 0.8 - alt * 0.3
        a_t, a_r = sp + err_t, sp + err_r
        a_eq = forcemodel.equivalent_amp_nm(a_free, k, Q)
        attractive = (a_eq < 45) or ratio > 0.6
        ph0 = 110.0 if attractive else 70.0
        ph_t = ph0 + self.rng.normal(0, 2, ideal.size)
        ph_r = ph0 + self.rng.normal(0, 2, ideal.size)
        fmax = forcemodel.predict_max_force(a_free, ratio, k, Q, p["probe"])
        mf = np.abs(self.rng.normal(0.3, 0.3, ideal.size)) * fmax
        mf[np.argmax(np.abs(np.diff(ideal, prepend=ideal[0])))] = fmax
        data = dict(Height=dict(Trace=h_t, Retrace=h_r), Amplitude=dict(Trace=a_t, Retrace=a_r),
                    Phase=dict(Trace=ph_t, Retrace=ph_r), Deflection=dict(Trace=0 * h_t, Retrace=0 * h_r),
                    ZSensor=dict(Trace=h_t, Retrace=h_r), Truth=dict(Trace=run["truth"][row], Retrace=run["truth"][row]),
                    MaxForce=dict(Trace=mf, Retrace=mf), MinForce=dict(Trace=-mf / 3, Retrace=-mf / 3),
                    NormMean=dict(Trace=mf / 10, Retrace=mf / 10))
        d_tr = (h_t - h_r) - np.mean(h_t - h_r)
        metrics = dict(error_rms=float(np.sqrt(np.mean(err_t ** 2))), trace_retrace_rms=float(np.sqrt(np.mean(d_tr ** 2))),
                       phase_mean=float(np.mean(ph_t)), attractive_fraction=float(np.mean(ph_t > 90)))
        run["lines"].append(dict(number=i, line=row, setpoint=sp, metrics=metrics,
                                 data={c: {dd: [float(v) for v in arr] for dd, arr in dirs.items()}
                                       for c, dirs in data.items()}))
        if len(run["lines"]) >= run["n_lines"]:
            run["status"] = "done"

    def _run_metrics(self, run):
        ms = [l["metrics"] for l in run["lines"]]
        if not ms:
            return {}
        return {k: float(np.sqrt(np.mean([m[k] ** 2 for m in ms]))) if "rms" in k else float(np.mean([m[k] for m in ms]))
                for k in ms[0]}
