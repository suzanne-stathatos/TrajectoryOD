#!/usr/bin/env python
"""Calibration metrics: detection-confidence reliability of
source / self-trained / trajectory-filtered / re-scored dumps on CFC22 kenai-channel. CPU only.

For every dump (predict.py --dump-detections schema, score >= 0.001), on the frames the matched
evaluation scores (auto-frame-offset 10 onward), each detection is matched greedily by score to an
unmatched GT box at IoU >= 0.5 -> (confidence, TP/FP). From that: D-ECE / MCE (15 bins on [0,1]) over
detections >= 0.1 and >= 0.01, the gate-region gap (mean conf - precision above the high gate),
densities above the gates, AUROC (ranking), AP50 (pooled, VOC-continuous; cross-checked against the
evaluator), and a label-aware temperature-scaling ceiling. Writes a markdown table, a JSON, per-row
(score, tp) arrays and a reliability-diagram grid.

  python evaluation/calibration_metrics.py --out $RUNS_ROOT/calibration [--rows a,b]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pseudo_label_selection import load_gt  # noqa: E402

X = paths.RUNS_ROOT
R = f"{X}/rescore"
ANN = f"{paths.CFC22_ROOT}/annotations_mot/kenai-channel"
AUTO = 10
GATES = {"yolo": (0.3, 0.1), "ddetr": (0.3, 0.1)}
AVG = "avg_k5_l0.01_m2"

# row -> (detector, dets_dir, eval_dir_with_results_json or None)
ROWS = {
    "source_raw":          ("yolo", f"{X}/unsup_trace_u/dets_src_kenai-channel", f"{R}/r1_source/eval_raw"),
    "source_avg":          ("yolo", f"{R}/r1_source/dump_{AVG}", f"{R}/r1_source/eval_{AVG}"),
    "source_avg_ownpt":    ("yolo", f"{R}/r1_source/dump_{AVG}_ownpt", f"{R}/r1_source/eval_{AVG}_ownpt"),
    "selftrain_raw":       ("yolo", f"{R}/selftrain/dets_kenai-channel", f"{R}/r1_selftrain/eval_raw"),
    "selftrain_avg":       ("yolo", f"{R}/r1_selftrain/dump_{AVG}", f"{R}/r1_selftrain/eval_{AVG}"),
    "selftrain_raw_ownpt": ("yolo", f"{R}/r1_selftrain/dump_raw_ownpt", f"{R}/r1_selftrain/eval_raw_ownpt"),
    "selftrain_avg_ownpt": ("yolo", f"{R}/r1_selftrain/dump_{AVG}_ownpt", f"{R}/r1_selftrain/eval_{AVG}_ownpt"),
    "trajonly_raw":        ("yolo", f"{R}/traj_only/dets_kenai-channel", f"{R}/traj_only/pred_kenai-channel"),
    "trajonly_avg":        ("yolo", f"{R}/r1_traj_only/dump_{AVG}", f"{R}/r1_traj_only/eval_{AVG}"),
    "trajonly_raw_ownpt":  ("yolo", f"{R}/r1_traj_only/dump_raw_ownpt", f"{R}/r1_traj_only/eval_raw_ownpt"),
    "trajonly_avg_ownpt":  ("yolo", f"{R}/r1_traj_only/dump_{AVG}_ownpt", f"{R}/r1_traj_only/eval_{AVG}_ownpt"),
    "trace_pft_raw":       ("yolo", f"{R}/trace_pft/dets_kenai-channel", f"{R}/r1_trace_pft/eval_raw"),
    "trace_pft_avg":       ("yolo", f"{R}/r1_trace_pft/dump_{AVG}", f"{R}/r1_trace_pft/eval_{AVG}"),
    "trace_pft_raw_ownpt": ("yolo", f"{R}/r1_trace_pft/dump_raw_ownpt", f"{R}/r1_trace_pft/eval_raw_ownpt"),
    "trace_pft_avg_ownpt": ("yolo", f"{R}/r1_trace_pft/dump_{AVG}_ownpt", f"{R}/r1_trace_pft/eval_{AVG}_ownpt"),
    "trace_softsum_raw":   ("yolo", f"{X}/offline_eval/dumps/cfc22_yolo_adapted", f"{X}/offline_eval/evals/cfc22_yolo_adapted/online"),
    "emseed_hinge_raw":    ("yolo", f"{X}/em_loop/select_round1/dets_kenai-channel", None),
    "ddetr_source_raw":    ("ddetr", f"{X}/unsup_trace_u/ddetr/dets_src_kenai-channel_full", None),
    "ddetr_trace_raw":     ("ddetr", f"{X}/offline_eval/dumps/cfc22_ddetr_adapted", f"{X}/offline_eval/evals/cfc22_ddetr_adapted/online"),
}


def iou_many(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1]); b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def process_clip(task):
    det_path, clip = task
    payload = json.load(open(det_path))
    W, H = payload["image_size"]
    gt_rows = load_gt(os.path.join(ANN, clip, "gt.txt"))
    gt = {}
    for fr, tid, x, y, w, h in gt_rows:
        gt.setdefault(fr - 1, []).append([x, y, x + w, y + h])
    first = min(gt) if gt else 0
    offset = max(0, first - AUTO) if AUTO >= 0 else 0
    scores, tps, n_gt, n_frames = [], [], 0, 0
    for stem, rows in payload["frames"].items():
        idx = int(stem)
        if idx < offset:
            continue
        n_frames += 1
        g = np.asarray(gt.get(idx, []), float).reshape(-1, 4)
        n_gt += len(g)
        if not rows:
            continue
        d = np.asarray(rows, float).reshape(-1, 5)
        order = np.argsort(-d[:, 4])
        d = d[order]
        xyxy = np.stack([(d[:, 0] - d[:, 2] / 2) * W, (d[:, 1] - d[:, 3] / 2) * H,
                         (d[:, 0] + d[:, 2] / 2) * W, (d[:, 1] + d[:, 3] / 2) * H], 1)
        used = np.zeros(len(g), bool)
        tp = np.zeros(len(d), bool)
        if len(g):
            for i in range(len(d)):
                ious = iou_many(xyxy[i], g)
                ious[used] = -1
                j = int(np.argmax(ious))
                if ious[j] >= 0.5:
                    tp[i] = True; used[j] = True
        scores.append(d[:, 4].astype(np.float32)); tps.append(tp)
    s = np.concatenate(scores) if scores else np.zeros(0, np.float32)
    t = np.concatenate(tps) if tps else np.zeros(0, bool)
    return s, t, n_gt, n_frames


def ece(conf, hit, nbins=15):
    edges = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, nbins - 1)
    e, m, bins = 0.0, 0.0, []
    for b in range(nbins):
        sel = idx == b
        if not sel.any():
            bins.append((float((edges[b] + edges[b + 1]) / 2), None, None, 0)); continue
        c, a, n = float(conf[sel].mean()), float(hit[sel].mean()), int(sel.sum())
        e += abs(a - c) * n / len(conf); m = max(m, abs(a - c))
        bins.append((c, a, float(edges[b]), n))
    return e, m, bins


def auroc(score, hit):
    from scipy.stats import rankdata
    if hit.all() or (~hit).any() is False or hit.sum() == 0:
        return float("nan")
    r = rankdata(score)
    n1, n0 = hit.sum(), (~hit).sum()
    return float((r[hit].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap50(score, hit, n_gt):
    order = np.argsort(-score)
    tp = np.cumsum(hit[order]); fp = np.cumsum(~hit[order])
    rec = tp / max(n_gt, 1); prec = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0.0], rec, [rec[-1] if len(rec) else 0.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    k = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[k + 1] - mrec[k]) * mpre[k + 1]))


def temperature_fit(score, hit):
    z = np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))
    y = hit.astype(float)
    best, bestT = None, 1.0
    for T in np.logspace(-1.3, 1.3, 120):
        p = 1 / (1 + np.exp(-z / T)); p = np.clip(p, 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if best is None or nll < best:
            best, bestT = nll, T
    return float(bestT), 1 / (1 + np.exp(-z / bestT))


def density_threshold(dets_dir, dens_per_frame):
    """Score above which `dets_dir` emits `dens_per_frame` detections per frame (all frames)."""
    S, n = [], 0
    for p in sorted(glob.glob(dets_dir + "/*.json")):
        fr = json.load(open(p))["frames"]; n += len(fr)
        for rows in fr.values():
            S += [r[4] for r in rows]
    S = np.sort(np.asarray(S))[::-1]
    k = min(max(int(round(dens_per_frame * n)), 1), len(S))
    return float(S[k - 1])


def hota_of(eval_dir):
    if not eval_dir:
        return None
    f = glob.glob(os.path.join(eval_dir, "results_*.json"))
    if not f:
        return None
    r = json.load(open(f[0]))
    try:
        return dict(mAP50=r["detection"]["mAP50"], HOTA=r["tracking_quality"]["HOTA"],
                    P=r["detection"]["precision"], R=r["detection"]["recall"], tracks=r["counting"]["total_pred_tracks"])
    except (KeyError, TypeError):
        # other evaluators (e.g. the same-backbone replay) use a flatter schema; take what is there
        flat = {}
        def walk(d):
            for k, v in (d.items() if isinstance(d, dict) else []):
                if isinstance(v, dict): walk(v)
                elif isinstance(v, (int, float)) and k in ("mAP50", "HOTA", "precision", "recall", "total_pred_tracks") and k not in flat:
                    flat[k] = v
        walk(r)
        return dict(mAP50=flat.get("mAP50", float("nan")), HOTA=flat.get("HOTA", float("nan")),
                    P=flat.get("precision", float("nan")), R=flat.get("recall", float("nan")), tracks=flat.get("total_pred_tracks", -1)) if flat else None


def main():
    global ANN, AUTO
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default=None, help="comma list; default = every row whose dump exists")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--extra", action="append", default=[],
                    help="extra row: name=detector=dets_dir[=eval_dir]; detector in yolo|ddetr (sets the gates), "
                         "or name=hi:lo=dets_dir[=eval_dir] for an explicit gate pair")
    ap.add_argument("--ann", default=ANN, help="MOT annotations dir of the target domain")
    ap.add_argument("--auto-offset", type=int, default=AUTO,
                    help="evaluate from (first annotated frame - N); CFC22 evals use 10, AnimalTrack uses a fixed offset 0 (pass -1 = all frames)")
    a = ap.parse_args()
    ANN = a.ann
    AUTO = a.auto_offset
    for e in a.extra:
        parts = e.split("=")
        name, det, ddir = parts[0], parts[1], parts[2]
        edir = parts[3] if len(parts) > 3 else None
        if det.startswith("auto:"):
            # label-free density rule: the high gate is the score at which
            # the method's SOURCE model emits, on the target frames, the box density measured on the source
            # domain's own validation labels (CFC22 1.868/frame); applied unchanged to source and adapted.
            _, src_dir, dens = det.split(":")
            hi = density_threshold(src_dir, float(dens)); GATES[name] = (hi, hi / 3); det = name
            print(f"{name}: density-rule gate {hi:.4f} (source {src_dir.rsplit('/', 1)[-1]} @ {dens}/frame)")
        elif ":" in det:
            hi, lo = (float(x) for x in det.split(":")); GATES[name] = (hi, lo); det = name
        ROWS[name] = (det, ddir, edir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = a.rows.split(",") if a.rows else [k for k, (_, d, _) in ROWS.items() if glob.glob(d + "/*.json")]
    results = {}
    with Pool(a.workers) as pool:
        for name in rows:
            det, ddir, edir = ROWS[name]
            files = sorted(glob.glob(ddir + "/*.json"))
            n_clips = len([d for d in os.listdir(ANN) if os.path.isdir(os.path.join(ANN, d))])
            if len(files) != n_clips:
                print(f"skip {name}: {len(files)} clip files (expected {n_clips})"); continue
            parts = pool.map(process_clip, [(f, os.path.basename(f)[:-5]) for f in files])
            s = np.concatenate([p[0] for p in parts]); t = np.concatenate([p[1] for p in parts])
            n_gt = sum(p[2] for p in parts); n_frames = sum(p[3] for p in parts)
            np.savez_compressed(out / f"{name}.npz", score=s, tp=t, n_gt=n_gt, n_frames=n_frames)
            hi, lo = GATES[det]
            det_family = det if det in ("yolo", "ddetr") else "other"
            m = dict(detector=det, n_dets=int(len(s)), n_gt=int(n_gt), n_frames=int(n_frames))
            floor_hi = 0.1
            for floor, tag in ((floor_hi, "ece_ge0.1"), (0.01, "ece_ge0.01")):
                sel = s >= floor
                e, mce, bins = ece(s[sel], t[sel]) if sel.any() else (float("nan"), float("nan"), [])
                m[tag] = e; m[tag.replace("ece", "mce")] = mce; m[tag + "_n"] = int(sel.sum())
                if floor == 0.1:
                    m["bins_ge0.1"] = bins
            g = s >= hi
            m["gate_gap"] = float(s[g].mean() - t[g].mean()) if g.any() else float("nan")
            m["prec_at_gate"] = float(t[g].mean()) if g.any() else float("nan")
            m["dens_hi"] = float(g.sum() / n_frames); m["dens_lo"] = float((s >= lo).sum() / n_frames)
            m["auroc"] = auroc(s, t); m["ap50"] = ap50(s, t, n_gt)
            # Label-aware ceiling: the temperature that minimises D-ECE on the POST-scaling >= 0.1
            # population (the same population the remap rows are scored on; an NLL-fit T on the raw
            # >= 0.1 set is a different population and not comparable). Best T over a log grid.
            z = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
            best = (float("nan"), 1.0)
            for T in np.logspace(-1.3, 1.3, 120):
                p = 1 / (1 + np.exp(np.clip(-z / T, -50, 50))); sel2 = p >= 0.1
                if sel2.sum() < 100:
                    continue
                v = ece(p[sel2], t[sel2])[0]
                if not (v >= best[0]):
                    best = (v, float(T))
            m["oracle_ece_ge0.1"], m["oracle_T"] = best
            T = best[1]
            m["eval"] = hota_of(edir)
            results[name] = m
            ev = m["eval"] or {}
            print(f"{name:22s} n={len(s):7d} AP50 {m['ap50']:.4f} (eval {ev.get('mAP50', float('nan')):.4f}) "
                  f"AUROC {m['auroc']:.4f} ECE>=.1 {m['ece_ge0.1']:.4f} (oracle {m['oracle_ece_ge0.1']:.4f}, T={T:.2f}) "
                  f"gap@hi {m['gate_gap']:+.4f} P@hi {m['prec_at_gate']:.3f} dens {m['dens_hi']:.2f}/{m['dens_lo']:.2f} "
                  f"HOTA {ev.get('HOTA', float('nan')):.4f}", flush=True)
    json.dump(results, open(out / "calibration_metrics.json", "w"), indent=1)
    # markdown table
    lines = ["| row | det | AP50 | AUROC | D-ECE>=0.1 | MCE | oracle-TS ECE | gap@gate | P@gate | dets/frame >=hi / >=lo | HOTA (fixed gate) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in results.items():
        ev = m["eval"] or {}
        lines.append(f"| {n} | {m['detector']} | {m['ap50']:.4f} | {m['auroc']:.4f} | {m['ece_ge0.1']:.4f} | {m['mce_ge0.1']:.3f} | "
                     f"{m['oracle_ece_ge0.1']:.4f} | {m['gate_gap']:+.4f} | {m['prec_at_gate']:.3f} | {m['dens_hi']:.2f} / {m['dens_lo']:.2f} | "
                     f"{ev.get('HOTA', float('nan')):.4f} |")
    open(out / "calibration_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # reliability grid
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(results); nc = 4; nr = int(np.ceil(len(names) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 3.0 * nr), squeeze=False)
        for ax, n in zip(axes.flat, names):
            b = [x for x in results[n]["bins_ge0.1"] if x[1] is not None]
            if b:
                ax.bar([x[2] for x in b], [x[1] for x in b], width=1 / 15, align="edge", alpha=0.7, label="precision")
                ax.plot([x[0] for x in b], [x[0] for x in b], "k--", lw=1)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(f"{n}\nECE {results[n]['ece_ge0.1']:.3f}  gap@gate {results[n]['gate_gap']:+.3f}", fontsize=8)
            ax.set_xlabel("confidence", fontsize=7); ax.set_ylabel("precision", fontsize=7); ax.tick_params(labelsize=7)
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(out / "reliability_grid.png", dpi=130); print("figure:", out / "reliability_grid.png")
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
