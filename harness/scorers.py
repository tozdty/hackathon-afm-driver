"""
scorers.py - our stand-in for the judges' scoring.  It reads the simulation-only channels (Truth, MaxForce, MinForce)
of the run a script returned, with the FULL client.  The scripts never see any of this.

These formulas are our reading of the problem statements and the organizers' Dec 16 answers; when the organizers say
more, only this file changes.
"""
import numpy as np
from scipy import ndimage

from afmkit import metrics


def _images(twin, run_id, channels):
    run = twin.run(run_id)
    return {c: run.image(c, "Trace") for c in channels}


def tip_widened_truth(truth, dx, case):
    """The best image the tip allows: Truth dilated by the true tip (sphere- or punch-on-cone)."""
    from harness.faketwin import FakeTwin  # reuse its tip geometry
    ft = FakeTwin(tip_radius=case["tip_radius"], half_angle=case["half_angle"], tip_shape=case["tip_shape"])
    tip = ft._tip(dx)
    return ndimage.grey_dilation(truth, structure=tip, mode="nearest")


def score_p1(twin, result, case, dx):
    im = _images(twin, result["final_run"], ["Height", "Truth", "MaxForce"])
    fid = metrics.height_vs_truth(im["Height"], im["Truth"])
    best = metrics.height_vs_truth(tip_widened_truth(im["Truth"], dx, case), im["Truth"])
    fmax = metrics.max_force_eval(im["MaxForce"])
    return dict(rmse_nm=fid["rmse"] * 1e9, corr=fid["corr"], tip_limit_rmse_nm=best["rmse"] * 1e9,
                max_force_nN=fmax * 1e9, hard_fail=fmax > 10e-9)


def score_p2(twin, result, case, dx):
    im = _images(twin, result["final_run"], ["Phase", "MaxForce", "MinForce"])
    ph = im["Phase"][:, 1:]
    return dict(max_force_nN=metrics.max_force_eval(im["MaxForce"]) * 1e9,
                p99_force_nN=float(np.nanpercentile(im["MaxForce"][:, 1:], 99)) * 1e9,
                min_force_nN=float(np.nanmin(im["MinForce"][:, 1:])) * 1e9,
                repulsive_share=float(np.nanmean(ph < 90)),
                lines_with_attractive=int(np.sum(np.nanmax(ph, axis=1) > 90)),
                hard_fail=bool(np.nanmean(ph < 90) < 0.95))


def score_p3(twin, result, case, dx, threshold_nm=None):
    # The organizers have not published the threshold.  On the twin (Dec 17, stiff/soft 1 um, 64 x 64) even a slow
    # 1 Hz image is ~3 nm from Truth (the tip itself limits it to ~1.7 nm), so a fixed 1 nm guess failed everything.
    # Default: only the force decides hard_fail; compare rmse_nm with p1's slow image of the same case.
    im = _images(twin, result["final_run"], ["Height", "Truth", "MaxForce", "Phase"])
    fid = metrics.height_vs_truth(im["Height"], im["Truth"])
    fmax = metrics.max_force_eval(im["MaxForce"])
    return dict(scan_time_s=result.get("scan_time_s"), rmse_nm=fid["rmse"] * 1e9, max_force_nN=fmax * 1e9,
                attractive_share=float(np.nanmean(im["Phase"][:, 1:] > 90)),
                # #3 asks for an attractive-mode scan: a mostly repulsive image does not count
                hard_fail=bool(fmax > 10e-9 or np.nanmean(im["Phase"][:, 1:] > 90) < 0.9 or (threshold_nm is not None and fid["rmse"] * 1e9 > threshold_nm)),
                note="fidelity threshold not published: compare rmse_nm with the p1 image of this case")


def score_p4(twin, result, case, dx):
    m = result.get("twin_metrics", {})
    return dict(error_rms_nm=m.get("error_rms", np.nan) * 1e9, trace_retrace_rms_nm=m.get("trace_retrace_rms", np.nan) * 1e9,
                settled_line=result.get("settled_line"), final_gain=result.get("final_gain"))


def score_p5(twin, result, case, dx):
    R, th = case["tip_radius"] * 1e9, case["half_angle"]
    return dict(radius_err_pct=100 * (result["radius_nm"] - R) / R,
                half_angle_err_pct=100 * (result["half_angle_deg"] - th) / th,
                shape_right=result["shape"] == case["tip_shape"],
                true=f"{R:.0f} nm, {th} deg, {case['tip_shape']}",
                got=f"{result['radius_nm']:.1f} nm, {result['half_angle_deg']:.1f} deg, {result['shape']}")


SCORERS = {1: score_p1, 2: score_p2, 3: score_p3, 4: score_p4, 5: score_p5}
