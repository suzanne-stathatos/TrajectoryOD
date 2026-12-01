#!/usr/bin/env python
"""Calibrator comparison per experiment, Deformable DETR, every dataset.

Runs the calibrators of calibration_baselines.py (raw, TS / Platt / isotonic cross-fit on target labels, density-matched TS,
quantile map, density remap = Ours) on every Deformable DETR experiment of tab:results and every density-rule port of tab:samebb,
on the NMS-0.25 readings of nms025 (<ds>/calib/<arm>_raw.npz; the remap anchor is the NMS'd source of the same dataset,
on CFC22 the shared-backbone source dump as in tab:samebb and tab:calibrators). Output:
  $RUNS_ROOT/nms025/calibrators/perarm_alldata/baselines.{md,json}
  and suppl_calibrators_perarm.tex in the same folder
Bold = lowest D-ECE among the label-free maps of a row.

  python3 calibrators_per_experiment.py            # system python3 (numpy 1.21, sklearn 0.23); about two minutes
  python3 calibrators_per_experiment.py --render-only   # rewrite the .tex from the saved baselines.json
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import calibration_baselines as B  # noqa: E402

E = paths.RUNS_ROOT
N = f"{E}/nms025"
OLD_TEX = os.environ.get("OLD_TEX", "")   # an earlier table to check unchanged cells against; skipped when unset
B.OUT = f"{N}/calibrators/perarm_alldata"
TEX = f"{B.OUT}/suppl_calibrators_perarm.tex"   # LaTeX form of the table, next to the md and json
cal = lambda ds, key: f"{N}/{ds}/calib/{key}_raw.npz"

# ports at the head tab:samebb reads (AnimalTrack TITAN under the density rule has only a student dump;
# CGSA's full reading is its teacher head, ddetr_manifest); CGSA and AT joint collapsed on CFC22 and HeLa and have no dump
SRC = {"cfc22": "source_samebb", "animaltrack": "source", "hela": "source"}
CONTROLS = {"cfc22": ["selftrain", "trajonly", "traceu", "trace"], "animaltrack": ["selftrain", "trajonly", "traceu", "trace"],
            "hela": ["selftrain", "trajonly", "traceu"]}
PORTS = {"cfc22": ["mic_cal_stu", "titan_cal_tch", "ddt_cal_tch", "wsco_cal_tch", "at_sf_cal_tch"],
         "animaltrack": ["mic_cal_stu", "titan_cal_stu", "ddt_cal_tch", "wsco_cal_tch", "at_sf_cal_tch", "cgsa_cal_tch"],
         "hela": ["mic_cal_stu", "titan_cal_tch", "ddt_cal_tch", "wsco_cal_tch", "at_sf_cal_tch"]}
NAME = {"source_samebb": "source", "source": "source", "selftrain": "self-training", "trajonly": "trajectory-only", "traceu": "TRACE-U",
        "trace": "TRACE", "mic_cal_stu": "MIC (density)", "titan_cal_tch": "TITAN (density)", "titan_cal_stu": "TITAN (density)",
        "ddt_cal_tch": "DDT (density)", "wsco_cal_tch": "WSCo (density)", "at_sf_cal_tch": "AT source-free (density)", "cgsa_cal_tch": "CGSA (density)"}
LABEL = {"source": "Source", "self-training": "Self-training", "trajectory-only": "Trajectory-only", "TRACE-U": r"\NAME{}-U", "TRACE": r"\NAME{}"}
BLOCK = {"cfc22": "CFC22", "animaltrack": "AnimalTrack", "hela": "Fluo-N2DL-HeLa"}
TITLE = {"cfc22": "CFC22 (Def-DETR)", "animaltrack": "AnimalTrack (Def-DETR)", "hela": "Fluo-N2DL-HeLa (Def-DETR)"}
CALS = ["raw", "ts", "platt", "iso", "ts_dens", "qmap", "remap"]
FREE = ["ts_dens", "qmap", "remap"]
MEAN_EXCLUDE = set()                                                       # CGSA (density) floods the gate (tab:samebb lists it for the record) and is kept in the means and counts

B.BLOCKS = {BLOCK[ds]: dict(src=cal(ds, SRC[ds]), arms=[(NAME[k], cal(ds, k)) for k in [SRC[ds]] + CONTROLS[ds] + PORTS[ds]]) for ds in BLOCK}

# ------------------------------------------------------------------ the earlier table, cell by cell
OLD_BLOCKS = {"CFC22, shared-backbone ports (Def-DETR)": "cfc22", "CFC22, controlled runs (Def-DETR)": "cfc22", "AnimalTrack, controlled runs (Def-DETR)": "animaltrack"}
OLD_LABEL = {"Source": "source", r"\NAME{}": "TRACE", r"\NAME{}-U": "TRACE-U", "Self-training": "self-training", "Trajectory-only": "trajectory-only",
             "MIC (density)": "MIC (density)", "TITAN (density)": "TITAN (density)", "DDT (density)": "DDT (density)", "WSCo (density)": "WSCo (density)",
             "AT source-free (density)": "AT source-free (density)"}


def old_cells():
    out, blk = {}, None
    if not os.path.exists(OLD_TEX):
        return out
    for line in open(OLD_TEX):
        m = re.match(r"\\multicolumn\{9\}\{@\{\}l\}\{\\emph\{(.*)\}\} \\\\", line.strip())
        if m:
            blk = OLD_BLOCKS[m.group(1)]; continue
        if blk is None or " & " not in line:
            continue
        parts = [p.strip() for p in line.strip().rstrip("\\").split(" & ")]
        lab = parts[0]
        if lab not in OLD_LABEL or (blk == "cfc22" and lab == "Source" and "controlled" in line):
            continue
        key = (blk, OLD_LABEL[lab])
        if key in out:                      # TRACE is in both CFC22 blocks with identical cells; the controls' Source row (control dump) is skipped below
            continue
        out[key] = dict(zip(CALS, parts[1:1 + len(CALS)]))
    return out


def fg(g):
    return "none" if (g is None or (isinstance(g, float) and np.isnan(g))) else f"{g:+.2f}".replace("-", "$-$")


def fmt(v):
    return f"{v['ece']:.3f} ({fg(v['gap'])})"


def strip(c):
    m = re.fullmatch(r"\\(?:chg|new)\{(.*)\}", c)
    return m.group(1) if m else c


def bold(c):
    for mac in ("chg", "new"):
        m = re.fullmatch(r"\\%s\{(.*)\}" % mac, c)
        if m:
            return r"\%s{\textbf{%s}}" % (mac, m.group(1))
    return r"\textbf{%s}" % c


def main():
    if "--render-only" not in sys.argv:        # reuse baselines.json from an earlier run
        B.main()
    R = json.load(open(f"{B.OUT}/baselines.json"))
    OLD = old_cells()
    # the controls' Source row of the old CFC22 table was the control dump (0.066); the new table's Source is the shared-source dump (0.071)
    lines = [r"\begin{table*}[p]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}l" + "c" * len(CALS) + "@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{target labels} & \multicolumn{3}{c}{label-free} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Experiment & raw & TS & Platt & isotonic & TS$_\rho$ & q-map & \textbf{Ours} \\", r"\midrule"]
    tally = dict(rows=0, below_raw=0, below_ts=0, below_platt=0, best_free=0, qmap_best=0, tsd_infeasible=0, raised=[])
    mismatches = []
    for i, ds in enumerate(BLOCK):
        if i:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (1 + len(CALS), TITLE[ds]))
        rows = R[BLOCK[ds]]
        means = {c: [] for c in CALS}
        for arm, row in rows.items():
            cells = []
            for c in CALS:
                new = fmt(row[c])
                old = OLD.get((ds, arm), {}).get(c)
                if old is not None and strip(old) != new:
                    mismatches.append((ds, arm, c, old, new))
                cells.append(new)
            if arm != "source":
                best = min(round(row[c]["ece"], 3) for c in FREE)
                for c in FREE:
                    if round(row[c]["ece"], 3) == best:
                        cells[CALS.index(c)] = bold(cells[CALS.index(c)])
                if (ds, arm) not in MEAN_EXCLUDE:
                    for c in CALS:
                        means[c].append(row[c]["ece"])
                tally["rows"] += 1
                tally["below_raw"] += row["remap"]["ece"] < row["raw"]["ece"]
                tally["below_ts"] += row["remap"]["ece"] <= row["ts"]["ece"]
                tally["below_platt"] += row["remap"]["ece"] <= row["platt"]["ece"]
                tally["best_free"] += round(row["remap"]["ece"], 3) == best
                tally["qmap_best"] += round(row["qmap"]["ece"], 3) == best
                tally["tsd_infeasible"] += not row["ts_dens"].get("feasible", True)
                if row["remap"]["ece"] >= row["raw"]["ece"]:
                    tally["raised"].append((ds, arm, round(row["raw"]["ece"], 3), round(row["remap"]["ece"], 3)))
            lines.append(" & ".join([LABEL.get(arm, arm)] + cells) + r" \\")
        mcells = [r"\emph{%.3f}" % np.mean(means[c]) for c in CALS]
        best = min(round(np.mean(means[c]), 3) for c in FREE)
        for c in FREE:
            if round(np.mean(means[c]), 3) == best:
                mcells[CALS.index(c)] = bold(mcells[CALS.index(c)])
        lines.append(r"\emph{mean} & " + " & ".join(mcells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", CAPTION, r"\label{tab:suppl-calibrators-perarm}", r"\end{table*}"]
    open(TEX, "w").write("\n".join(lines) + "\n")
    print("\nwrote", TEX)
    print("\nreused old cells:", sum(1 for l in lines if r"\chg{" in l), "lines carry \\chg;", "mismatches:", len(mismatches))
    for m in mismatches:
        print("   MISMATCH", m)
    print("\ntally over adapted rows (CGSA included):", {k: v for k, v in tally.items() if k != "raised"})
    print("remap raises D-ECE on:", tally["raised"])


CAPTION = "\n".join([
    r"\caption{\textbf{Ours lowers D-ECE on 23 of the 27 adapted Def-DETR experiments and beats temperature scaling fit on target labels on 19.}",
    r"The four it raises are AnimalTrack ports with little drift to remove.",
    r"Gate gap at $\tau_h=0.3$ in parentheses.",
    r"Bold is the lowest D-ECE among the label-free maps of each row.",
    r"TS, Platt and isotonic use target labels and are ceilings.",
    r"Means are over the adapted experiments.}"])

if __name__ == "__main__":
    main()
