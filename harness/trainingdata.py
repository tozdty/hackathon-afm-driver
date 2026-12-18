"""
trainingdata.py - turns the saved training runs (data/train_*.npz + .json, from harness/collect_training.py) into one
table: one row per scanned line, with the settings it was scanned with, the Truth-free numbers the scripts compute at
run time (the SAME functions: metrics.line_stats, quality.quality_features, sampleid.line_features) and the answers
only the simulation knows (MaxForce, MinForce, Height vs Truth).  Development only.

    rows = load_rows()          # list of dicts
"""
import glob
import json
import os

import numpy as np

from afmkit import forcemodel, metrics, physics, quality, sampleid

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class ArrLine:
    """A stand-in for heldscan.LineData built from saved arrays, so the run-time functions work on training data."""

    def __init__(self, d, i, settings, setpoint_m):
        self.data = {}
        for key in d.files:
            if key.endswith("_Trace") or key.endswith("_Retrace"):
                ch, direction = key.rsplit("_", 1)
                self.data.setdefault(ch, {})[direction] = np.asarray(d[key][i], float)
        self.settings = settings
        self.setpoint_m = setpoint_m
        self.stats = {}
        self.number = i


def line_truth_error(h, t):
    """Height vs Truth on one line: subtract the best straight line from Height - Truth, then RMS (first pixel
    skipped).  The per-line version of the organizers' plane-fit RMS."""
    d = np.asarray(h, float)[1:] - np.asarray(t, float)[1:]
    if not np.isfinite(d).any():
        return np.nan
    return metrics.rms(metrics.flatten_line(d))


def load_file(path, skip_settle=1):
    d = np.load(path)
    with open(path[:-4] + ".json") as f:
        meta = json.load(f)
    inst = meta["instrument"]
    k, Q = float(inst["k"]), float(inst["Q"])
    vpd = float(inst["volts_per_drive"])
    # the same instrument numbers the scripts set in instrument.prepare, for the physics features
    physics.set_instrument(float(inst["drive_freq"]) / float(inst["f0"]), Q, float(inst["free_phase"]),
                           float(meta["scan_size"]), k)
    scale = (k / Q) / (forcemodel.K_REF / forcemodel.Q_REF)     # AC240-equivalent amplitude factor
    rows = []
    op = d["op_index"]
    for i in range(len(op)):
        # the first line(s) of every block are settling lines; the very first two lines of the image too
        first_of_block = i == 0 or op[i] != op[i - 1]
        pos = 0
        j = i
        while j > 0 and op[j - 1] == op[i]:
            pos += 1
            j -= 1
        if pos < skip_settle or i < 2 or op[i] < 0:
            continue
        settings = dict(setpoint_ac=float(d["setpoint_ac"][i]), gain=float(d["gain"][i]),
                        drive_amp=float(d["drive_amp"][i]), scan_rate=float(d["scan_rate"][i]))
        a0 = float(d["a0_m"][i])
        ratio = settings["setpoint_ac"] / (settings["drive_amp"] * vpd)
        line = ArrLine(d, i, settings, float(d["setpoint_m"][i]))
        st = metrics.line_stats(line, a0)
        line.stats = st
        qf = quality.quality_features(line, a0)
        sf = sampleid.line_features(line.data["Height"]["Trace"], line.data["Phase"]["Trace"], meta["scan_size"])
        mf = np.r_[line.data["MaxForce"]["Trace"][1:], line.data["MaxForce"]["Retrace"][1:]]
        nf = np.r_[line.data["MinForce"]["Trace"][1:], line.data["MinForce"]["Retrace"][1:]]
        rows.append(dict(
            file=os.path.basename(path), probe=meta["probe"], sample=meta["sample"], scan_size=meta["scan_size"],
            points=meta["points"], seed=meta["seed"], op=int(op[i]), first_of_block=first_of_block,
            a0_nm=a0 * 1e9, a_eq_nm=a0 * 1e9 * scale, ratio=ratio, gain=settings["gain"], rate=settings["scan_rate"],
            squeeze_eq_nm=a0 * 1e9 * scale * (1 - ratio),
            maxforce_nN=float(np.nanmax(mf)) * 1e9, minforce_nN=float(np.nanmin(nf)) * 1e9,
            truth_err_nm=line_truth_error(line.data["Height"]["Trace"], line.data["Truth"]["Trace"]) * 1e9,
            truth_range_nm=float(np.nanpercentile(line.data["Truth"]["Trace"], 98)
                                 - np.nanpercentile(line.data["Truth"]["Trace"], 2)) * 1e9,
            stats=st, qf=qf, sf=sf, k=k, Q=Q))
    return rows


def load_rows(pattern="train_*.npz", folder=DATA):
    rows = []
    for p in sorted(glob.glob(os.path.join(folder, pattern))):
        try:
            rows += load_file(p)
        except Exception as e:  # a half-written file must not stop training
            print(f"skipped {p}: {e!r}")
    return rows
