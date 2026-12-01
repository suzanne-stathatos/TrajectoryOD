#!/usr/bin/env python
"""Calibrator comparison, one adapted run per (dataset, detector).

Runs the calibrators of calibration_baselines.py (raw, TS / Platt / isotonic cross-fit on target labels, density-matched
TS, quantile map, density remap) on the six adapted runs of tab:results: TRACE on CFC22 and AnimalTrack, TRACE-U on
Fluo-N2DL-HeLa (it has no TRACE row), YOLOv5 and Deformable DETR each. Inputs are the per-detection arrays behind tab:results
(calibration_metrics.py npz; Def-DETR under per-frame NMS 0.25, nms025), and the remap anchor is the same source
dump tab:results uses, so the raw and remap cells reproduce its "D-ECE raw / remap" columns.

  python calibrators_trace_only.py      # -> $RUNS_ROOT/calibrators_trace/baselines.{md,json}
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import calibration_baselines as B  # noqa: E402

E = paths.RUNS_ROOT
C, N = f"{E}/calibration", f"{E}/nms025"
# (column, run, source npz, adapted npz, (raw, remap) D-ECE printed in tab:results)
RUNS = [
    ("CFC22, YOLOv5", "TRACE", f"{C}/source_raw.npz", f"{C}/trace_pft_raw.npz", (0.296, 0.111)),
    ("CFC22, Def-DETR", "TRACE", f"{N}/cfc22/calib/source_samebb_raw.npz", f"{N}/cfc22/calib/trace_raw.npz", (0.261, 0.162)),
    ("AnimalTrack, YOLOv5", "TRACE", f"{C}/at_yolo/at_yolo_source.npz", f"{C}/at_yolo/at_yolo_trace.npz", (0.050, 0.075)),
    ("AnimalTrack, Def-DETR", "TRACE", f"{N}/animaltrack/calib/source_raw.npz", f"{N}/animaltrack/calib/trace_raw.npz", (0.250, 0.062)),
    ("Fluo-N2DL-HeLa, YOLOv5", "TRACE-U", f"{C}/hela/hela_yolo_source_raw.npz", f"{C}/hela/hela_yolo_traceu_raw.npz", (0.187, 0.184)),
    ("Fluo-N2DL-HeLa, Def-DETR", "TRACE-U", f"{N}/hela/calib/source_raw.npz", f"{N}/hela/calib/traceu_raw.npz", (0.148, 0.133)),
]
B.BLOCKS = {col: dict(src=src, arms=[(run, npz)]) for col, run, src, npz, _ in RUNS}
B.OUT = f"{E}/calibrators_trace"

if __name__ == "__main__":
    B.main()
    R = json.load(open(f"{B.OUT}/baselines.json"))
    M = ["raw", "ts", "platt", "iso", "ts_dens", "qmap", "remap"]
    print("\n" + f"{'':26s}" + "".join(f"{m:>9s}" for m in M) + "  TS_rho feasible | tab:results raw/remap reproduced")
    for col, run, _, _, (e_raw, e_remap) in RUNS:
        r = R[col][run]
        ok = abs(r["raw"]["ece"] - e_raw) < 6e-4 and abs(r["remap"]["ece"] - e_remap) < 6e-4
        print(f"{col:26s}" + "".join(f"{r[m]['ece']:9.3f}" for m in M) + f"  {str(r['ts_dens']['feasible']):15s} | {ok}")
