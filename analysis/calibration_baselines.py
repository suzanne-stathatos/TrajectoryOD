#!/usr/bin/env python
"""Calibration BASELINES for the Deformable-DETR rows.

Compares the label-free source-density remap against the standard post-hoc calibrators on every Def-DETR arm for
which calibration_metrics.py saved per-detection arrays (score, tp, n_frames; calibration_metrics.py npz):

  label-AWARE (fit on TARGET labels, 2-fold cross-fit over a fixed random split of the detections; upper bounds a
  source-free method is not allowed to use):
    ts        temperature scaling                 sigma(logit(s) / T)
    platt     Platt scaling                       sigma(a * logit(s) + b)
    iso       isotonic regression of tp on score
  label-FREE (use only the frozen SOURCE detector's scores on the same unlabeled target frames):
    ts_dens   temperature chosen so the density above the high gate equals the source's (infeasible when the
              matched score and the gate lie on opposite sides of 0.5: temperature scaling fixes 0.5; raw kept)
    qmap      full quantile map onto the source's score distribution (density-rank aligned)
    remap     OURS: piecewise-linear map sending the scores at the source's densities above the two tracker
              gates onto those gates (testtime_rescore.py calibrate)
    remap_lg  the same two-point match, linear in logit space (a two-point "Platt" fit without labels)

All maps are monotone, so tp flags (greedy IoU-0.5 matching in score order) and AP50 are unchanged. Metrics follow the
calibration_metrics.py: D-ECE over 15 bins on detections with calibrated score >= 0.1; gap = mean confidence - precision above the
high gate; boxes/frame above the high gate.

  python calibration_baselines.py            # CFC22 shared backbone + controls, AnimalTrack
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation.calibration_metrics import ece  # noqa: E402

C = f"{paths.RUNS_ROOT}/calibration"
OUT = f"{C}/baselines_ddetr"
GH, GL, FLOOR = 0.3, 0.1, 0.1
EPS = 1e-6


def logit(s):
    s = np.clip(s, EPS, 1 - EPS)
    return np.log(s / (1 - s))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def load(path):
    z = np.load(path)
    return z["score"].astype(np.float64), z["tp"].astype(bool), int(z["n_frames"])


def stats(conf, hit, nf):
    sel = conf >= FLOOR
    e = ece(conf[sel], hit[sel])[0] if sel.sum() > 0 else float("nan")
    hi = conf >= GH
    gap = float(conf[hi].mean() - hit[hi].mean()) if hi.any() else float("nan")
    prec = float(hit[hi].mean()) if hi.any() else float("nan")
    return dict(ece=float(e), gap=gap, prec=prec, dens=float(hi.sum() / nf))


# ------------------------------------------------------------------ label-aware (cross-fit on target labels)
def fit_ts(s, y):
    z = logit(s); best, bT = None, 1.0
    for T in np.logspace(-1.3, 1.3, 120):
        p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if best is None or nll < best:
            best, bT = nll, T
    return lambda q, T=bT: sigmoid(logit(q) / T)


def fit_platt(s, y):
    from sklearn.linear_model import LogisticRegression
    z = logit(s).reshape(-1, 1)
    if y.min() == y.max():
        return lambda q: np.full(len(q), float(y.mean()))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(z, y.astype(int))
    a_, b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return lambda q, a=a_, b=b_: sigmoid(a * logit(q) + b)


def fit_iso(s, y):
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y)
    return lambda q: ir.predict(q)


def crossfit(fit, s, hit, seed=0):
    rng = np.random.default_rng(seed); m = rng.random(len(s)) < 0.5
    y = hit.astype(float); out = np.empty_like(s)
    out[~m] = fit(s[m], y[m])(s[~m]); out[m] = fit(s[~m], y[~m])(s[m])
    return out


# ------------------------------------------------------------------ label-free (source scores on the same frames)
def thr_at_density(s_desc, nf, dens):
    k = int(round(dens * nf)); k = min(max(k, 1), len(s_desc))
    return float(s_desc[k - 1])


def remap_two_gate(s, nf, src, nf_src, logit_space=False):
    sd = np.sort(s)[::-1]
    dH, dL = (src >= GH).sum() / nf_src, (src >= GL).sum() / nf_src
    tH, tL = thr_at_density(sd, nf, dH), thr_at_density(sd, nf, dL)
    if logit_space:
        zH, zL = logit(np.array([tH, tL])); yH, yL = logit(np.array([GH, GL]))
        if abs(zH - zL) < 1e-9:
            return s.copy(), (tH, tL)
        a = (yH - yL) / (zH - zL); b = yH - a * zH
        return sigmoid(a * logit(s) + b), (tH, tL)
    xs = np.array([0.0, 0.001, tL, tH, 1.0]); ys = np.array([0.0, 0.001, GL, GH, 1.0])
    if not np.all(np.diff(xs) > 0):   # degenerate thresholds (saturated or starved arm): fall back to a strict sort
        xs = np.maximum.accumulate(xs + np.arange(5) * 1e-9)
    return np.interp(s, xs, ys), (tH, tL)


def qmap(s, nf, src, nf_src):
    """k-th highest adapted score (per frame) -> k-th highest source score (per frame)."""
    order = np.argsort(-s, kind="stable"); ss = np.sort(src)[::-1]
    dens_rank = (np.arange(len(s)) + 0.5) / nf              # boxes/frame emitted down to this detection
    idx = np.minimum((dens_rank * nf_src).astype(np.int64), len(ss) - 1)
    out = np.empty_like(s); out[order] = ss[idx]
    return out


def ts_dens(s, nf, src, nf_src):
    """Label-free temperature: T such that the density above the high gate equals the source's. Temperature scaling
    fixes the score 0.5, so this exists only when the matched threshold t_H lies on the gate's side of 0.5."""
    tH = thr_at_density(np.sort(s)[::-1], nf, (src >= GH).sum() / nf_src)
    zt, zg = float(logit(np.array([tH]))[0]), float(logit(np.array([GH]))[0])
    if zt * zg <= 0:
        return s.copy(), None          # infeasible: no temperature moves t_H across 0.5
    return sigmoid(logit(s) * (zg / zt)), zt / zg


METHODS = ["raw", "ts", "platt", "iso", "ts_dens", "qmap", "remap", "remap_lg"]
LABEL = {"raw": "raw", "ts": "TS (labels)", "platt": "Platt (labels)", "iso": "isotonic (labels)",
         "ts_dens": "TS, density-matched", "qmap": "quantile map to source", "remap": "density remap (ours)",
         "remap_lg": "density remap, logit"}

BLOCKS = {
    "CFC22 shared backbone": dict(src=f"{C}/samebb/ddetr_source_cfc22_source.npz", arms=[
        ("shared source", f"{C}/samebb/ddetr_source_cfc22_source.npz"),
        ("TRACE (frozen)", f"{C}/samebb/ddetr_trace_frozen_cfc22_adapted.npz"),
        ("TRACE (EMA)", f"{C}/samebb/ddetr_trace_ema_cfc22_adapted.npz"),
        ("MIC", f"{C}/samebb/ddetr_mic_cfc22_adapted_stu.npz"),
        ("MIC, cal.", f"{C}/samebb/ddetr_mic_cal_cfc22_adapted_stu.npz"),
        ("TITAN", f"{C}/samebb/ddetr_titan_cfc22_adapted_tch.npz"),
        ("TITAN, cal.", f"{C}/samebb/ddetr_titan_cal_cfc22_adapted_tch.npz"),
        ("DDT", f"{C}/samebb/ddetr_ddt_cfc22_adapted_tch.npz"),
        ("DDT, cal.", f"{C}/samebb/ddetr_ddt_cal_cfc22_adapted_tch.npz"),
        ("WSCo, cal.", f"{C}/samebb/ddetr_wsco_cal_cfc22_adapted_tch.npz"),
        ("AT source-free, cal.", f"{C}/samebb/ddetr_at_sf_cal_cfc22_adapted_tch.npz")]),
    "CFC22 controls": dict(src=f"{C}/ddetr_source_raw.npz", arms=[
        ("source", f"{C}/ddetr_source_raw.npz"),
        ("self-training", f"{C}/ddetr_ctrl/ddetr_ctrl_selftrain.npz"),
        ("trajectory-only", f"{C}/ddetr_ctrl/ddetr_ctrl_trajonly.npz"),
        ("TRACE-U", f"{C}/ddetr_ctrl/ddetr_ctrl_srcmodel.npz"),
        ("TRACE", f"{C}/ddetr_trace_raw.npz")]),
    "AnimalTrack": dict(src=f"{C}/at_ddetr/at_ddetr_source.npz", arms=[
        ("source", f"{C}/at_ddetr/at_ddetr_source.npz"),
        ("self-training", f"{C}/at_ddetr/at_ddetr_selftrain.npz"),
        ("trajectory-only", f"{C}/at_ddetr/at_ddetr_trajonly.npz"),
        ("TRACE-U", f"{C}/at_traceu/at_ddetr_traceu.npz"),
        ("TRACE", f"{C}/at_ddetr/at_ddetr_trace.npz")]),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    results, lines = {}, []
    for block, spec in BLOCKS.items():
        if not os.path.exists(spec["src"]):
            print("missing source npz", spec["src"]); continue
        src, _, nf_src = load(spec["src"])
        lines += [f"\n### {block} — D-ECE (gap at 0.3) per calibrator", "",
                  "| arm | " + " | ".join(LABEL[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
        results[block] = {}
        for name, path in spec["arms"]:
            if not os.path.exists(path):
                print("missing", path); continue
            s, hit, nf = load(path)
            tsd = ts_dens(s, nf, src, nf_src)
            cal = {"raw": s,
                   "ts": crossfit(fit_ts, s, hit), "platt": crossfit(fit_platt, s, hit), "iso": crossfit(fit_iso, s, hit),
                   "ts_dens": tsd[0], "qmap": qmap(s, nf, src, nf_src),
                   "remap": remap_two_gate(s, nf, src, nf_src)[0], "remap_lg": remap_two_gate(s, nf, src, nf_src, True)[0]}
            row = {m: stats(cal[m], hit, nf) for m in METHODS}
            row["ts_dens"]["feasible"] = tsd[1] is not None
            results[block][name] = row
            cell = lambda r: "--" if np.isnan(r["ece"]) else f"{r['ece']:.3f} ({r['gap']:+.2f})" if not np.isnan(r["gap"]) else f"{r['ece']:.3f} (none)"
            lines.append(f"| {name} | " + " | ".join(cell(row[m]) for m in METHODS) + " |")
            print(f"{block:24s} {name:22s} " + "  ".join(f"{m} {row[m]['ece']:.3f}" for m in METHODS), flush=True)
        R = results[block]
        if R:
            mean = {m: np.nanmean([R[a][m]["ece"] for a in R]) for m in METHODS}
            lines.append("| **mean** | " + " | ".join(f"**{mean[m]:.3f}**" for m in METHODS) + " |")
            adapted = [a for a in R if "source" not in a]
            beats_ts = sum(R[a]["remap"]["ece"] <= R[a]["ts"]["ece"] for a in adapted)
            beats_q = sum(R[a]["remap"]["ece"] <= R[a]["qmap"]["ece"] for a in adapted)
            lines.append(f"\nAdapted arms ({len(adapted)}): remap <= label-aware TS on {beats_ts}; remap <= quantile map on {beats_q}; "
                         f"density-matched TS infeasible on {sum(not R[a]['ts_dens'].get('feasible', True) for a in adapted)}; "
                         f"best label-free by mean ECE: {min(['ts_dens', 'qmap', 'remap', 'remap_lg'], key=lambda m: mean[m])}.")
    json.dump(results, open(f"{OUT}/baselines.json", "w"), indent=1)
    open(f"{OUT}/baselines.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("\nwrote", OUT)


if __name__ == "__main__":
    main()
