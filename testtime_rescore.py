#!/usr/bin/env python
"""Test-time trajectory re-scoring (Seq-NMS-style tubelet averaging) and the label-free
operating-point remap, for a detector's OUTPUT before the fixed online evaluation tracker.

Two operators, both label-free and source-free at run time:

  rescore  : link the raw detections (score >= low) over the WHOLE clip with the repo's own
             ByteTrack backend, forward and backward (fused by max), and give every detection
             on a tubelet of >= min_len frames the mean score of that tubelet inside +-k frames
             (k=None: whole tubelet). Detections on no tubelet keep score * gamma (gamma 1 =
             unchanged). Rank-based mAP50 rises because true tubelets are longer and more
             confident than false ones; the fixed-gate HOTA of an over-confident adapted model
             can FALL (false tubelets average above the gate), which is why the operating point
             below is reported alongside. Recipe fixed on the SOURCE domain (kenai-val, R0):
             mode avg, k=5, low 0.01, high 0.3, min_len 2, gamma 1, fwd+bwd.
  calibrate: rank-preserving piecewise-linear remap of scores so that the model's per-frame
             density of detections above 0.3 / 0.1 on the target frames equals the FROZEN
             SOURCE's (its dump on the same frames): mAP50 unchanged by construction, only the
             fixed-gate tracker sees a difference. Needs the whole domain's scores, so it runs
             on dumps (predict.py --dump-detections -> calibrate -> predict.py --model-type detfile).

predict.py integration: --test-time-rescoring (+ --ttr-k/--ttr-low/--ttr-high/--ttr-min-len/
--ttr-mode/--ttr-no-backward) applies `rescore` per clip between detection and the tracker;
the raw detections are what --dump-detections writes. Default OFF everywhere.

CLI on dumps (schema of predict.py --dump-detections: {"image_size":[W,H],
"frames":{stem:[[cx,cy,w,h,score],...]}}, boxes normalised to the original image):
  python testtime_rescore.py rescore   --dets-dir D --out-dir O [--k 5 --low 0.01 --min-len 2 ...]
  python testtime_rescore.py calibrate --dets-dir D --reference SRC_DUMP --out-dir O [--gates 0.3 0.1]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracker.tracking_utils import KalmanBoxTracker, TrackManager  # noqa: E402

RECIPE_R0 = dict(mode="avg", k=5, low=0.01, high=0.3, min_len=2, gamma=1.0, backward=True,
                 iou=0.01, max_age=27)


def _nms_keep(arr, thr):
    """Greedy per-frame NMS on [N,5] (cx,cy,w,h,score); returns the indices to keep (score order)."""
    if arr.shape[0] == 0:
        return np.array([], int)
    x1 = arr[:, 0] - arr[:, 2] / 2; y1 = arr[:, 1] - arr[:, 3] / 2
    x2 = arr[:, 0] + arr[:, 2] / 2; y2 = arr[:, 1] + arr[:, 3] / 2
    area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = np.argsort(-arr[:, 4]); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih; iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[iou < thr]
    return np.array(keep, int)


def _link(frame_dets, order, high, low, iou, max_age, img, nms=None):
    """ByteTrack over frames in `order` (square `img` canvas, the harvest convention).
    frame_dets: list over frames of float arrays [N,5] (cx,cy,w,h,score) normalised to the
    original image. `nms`: per-frame NMS IoU applied to the linking POOL only (dense set-prediction
    heads emit hundreds of overlapping queries per frame; the output keeps every detection).
    Returns {(frame_idx, det_idx): track_id}."""
    KalmanBoxTracker.reset_count()
    tr = TrackManager(frame_width=img, frame_height=img, high_thresh=high, low_thresh=low,
                      iou_threshold=iou, max_age=max_age, min_hits=1,
                      angle_gate_threshold=180.0, tracker_type="bytetrack")
    assign = {}
    for step, fi in enumerate(order):
        arr = frame_dets[fi]
        keep = np.where(arr[:, 4] >= low)[0] if arr.shape[0] else np.array([], int)
        if keep.size and nms is not None:
            keep = keep[_nms_keep(arr[keep], nms)]
        if keep.size:
            a = arr[keep]
            boxes = np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                              a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], 1).astype(np.float32) * img
            w = boxes[:, 2] - boxes[:, 0]
            h = boxes[:, 3] - boxes[:, 1]
            ok = (w > 1) & (h > 1) & np.isfinite(boxes).all(1)
            boxes, scores, keep = boxes[ok], a[ok, 4].astype(np.float32), keep[ok]
            d2t = tr.update(boxes, scores, step)
            for di, tid in d2t.items():
                assign[(fi, int(keep[di]))] = tid
        else:
            tr.update(np.empty((0, 4)), np.empty((0,)), step)
    return assign


def _tubelet_scores(frame_dets, assign, k, mode, min_len):
    tracks = {}
    for (fi, di), tid in assign.items():
        tracks.setdefault(tid, []).append((fi, di, float(frame_dets[fi][di, 4])))
    out = {}
    for dets in tracks.values():
        if len(dets) < min_len:
            continue
        dets.sort()
        fr = np.array([d[0] for d in dets])
        sc = np.array([d[2] for d in dets])
        for fi, di, s in dets:
            m = np.abs(fr - fi) <= k if k is not None else np.ones_like(fr, bool)
            seg = sc[m]
            if mode == "logit":
                c = np.clip(seg, 1e-4, 1 - 1e-4)
                v = float(1.0 / (1.0 + np.exp(-np.log(c / (1 - c)).mean())))
            else:
                v = float(seg.mean())
            if mode == "boost":
                v = max(v, s)
            out[(fi, di)] = v
    return out


def rescore_frames(frame_dets, image_size, mode="avg", k=5, low=0.01, high=0.3, min_len=2,
                   gamma=1.0, backward=True, iou=0.01, max_age=27, nms=None):
    """Return (new_scores per frame, stats). frame_dets as in _link."""
    n = len(frame_dets)
    passes = [_link(frame_dets, list(range(n)), high, low, iou, max_age, image_size, nms)]
    if backward:
        passes.append(_link(frame_dets, list(range(n - 1, -1, -1)), high, low, iou, max_age, image_size, nms))
    fused = {}
    for a in passes:
        for key, v in _tubelet_scores(frame_dets, a, k, mode, min_len).items():
            fused[key] = max(fused.get(key, 0.0), v)
    stats = dict(n_dets=0, n_on_tubelet=0, n_raised=0, n_lowered=0)
    new_scores = []
    for fi, arr in enumerate(frame_dets):
        s = arr[:, 4].astype(float).copy() if arr.shape[0] else np.empty((0,))
        for di in range(arr.shape[0]):
            stats["n_dets"] += 1
            if (fi, di) in fused:
                v = fused[(fi, di)]
                stats["n_on_tubelet"] += 1
                stats["n_raised"] += int(v > s[di] + 1e-9)
                stats["n_lowered"] += int(v < s[di] - 1e-9)
                s[di] = v
            else:
                s[di] = s[di] * gamma
        new_scores.append(s)
    return new_scores, stats


def apply_to_detections(detections, image_size, **recipe):
    """predict.py hook. `detections`: list over frames of (boxes_cxcywh tensor normalised to the
    original image, scores tensor). Returns the same structure with re-scored scores."""
    import torch
    frame_dets = []
    for boxes, scores in detections:
        if boxes.numel() > 0:
            frame_dets.append(np.concatenate([boxes.detach().cpu().numpy().reshape(-1, 4),
                                              scores.detach().cpu().numpy().reshape(-1, 1)], 1).astype(float))
        else:
            frame_dets.append(np.empty((0, 5)))
    new_scores, stats = rescore_frames(frame_dets, image_size, **recipe)
    out = []
    for (boxes, scores), s in zip(detections, new_scores):
        if boxes.numel() > 0:
            out.append((boxes, torch.as_tensor(s, dtype=scores.dtype, device=scores.device)))
        else:
            out.append((boxes, scores))
    return out, stats


def _load_dump(p):
    payload = json.load(open(p))
    stems = sorted(payload["frames"], key=lambda s: int(s) if s.isdigit() else s)
    return payload, stems, [np.asarray(payload["frames"][s], float).reshape(-1, 5) for s in stems]


def cli_rescore(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tot = dict(n_dets=0, n_on_tubelet=0, n_raised=0, n_lowered=0)
    for p in sorted(Path(a.dets_dir).glob("*.json")):
        payload, stems, frame_dets = _load_dump(p)
        new_scores, st = rescore_frames(frame_dets, a.image_size, mode=a.mode, k=a.k, low=a.low,
                                        high=a.high, min_len=a.min_len, gamma=a.gamma,
                                        backward=not a.no_backward, iou=a.iou, max_age=a.max_age,
                                        nms=(a.nms if a.nms > 0 else None))
        for key in tot:
            tot[key] += int(st[key])
        new_frames = {}
        for s, arr, ns in zip(stems, frame_dets, new_scores):
            new_frames[s] = [[round(float(v), 6) for v in d[:4]] + [round(float(x), 6)] for d, x in zip(arr, ns)]
        json.dump({"image_size": payload["image_size"], "frames": new_frames}, open(out / p.name, "w"))
    json.dump({**{k: v for k, v in vars(a).items() if k != "func"}, **tot}, open(out / "_rescore_stats.txt", "w"), indent=1)
    print(json.dumps(tot))


def _scores_of(dump_dir):
    S, n_frames = [], 0
    for p in sorted(Path(dump_dir).glob("*.json")):
        fr = json.load(open(p))["frames"]
        n_frames += len(fr)
        for rows in fr.values():
            S += [r[4] for r in rows]
    return np.asarray(S), n_frames


def cli_calibrate(a):
    ref, nf_ref = _scores_of(a.reference)
    ada, nf_ada = _scores_of(a.dets_dir)
    gH, gL = a.gates
    dH, dL = (ref >= gH).sum() / nf_ref, (ref >= gL).sum() / nf_ref
    aH, aL = (ada >= gH).sum() / nf_ada, (ada >= gL).sum() / nf_ada
    srt = np.sort(ada)[::-1]
    tH = float(srt[min(int(round(dH * nf_ada)), len(srt)) - 1])
    tL = float(srt[min(int(round(dL * nf_ada)), len(srt)) - 1])
    print(f"reference density/frame >= {gH}: {dH:.3f}  >= {gL}: {dL:.3f} | this model at the same gates: {aH:.3f} / {aL:.3f}")
    print(f"thresholds matching the reference densities: t_H = {tH:.4f}  t_L = {tL:.4f}")
    xs = np.array([0.0, 0.001, tL, tH, 1.0])
    ys = np.array([0.0, 0.001, gL, gH, 1.0])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.dets_dir).glob("*.json")):
        d = json.load(open(p))
        for rows in d["frames"].values():
            for r in rows:
                r[4] = round(float(np.interp(r[4], xs, ys)), 6)
        json.dump(d, open(out / p.name, "w"))
    json.dump(dict(tH=tH, tL=tL, dH=dH, dL=dL, aH=aH, aL=aL), open(out / "_calib.txt", "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rescore")
    r.add_argument("--dets-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--mode", choices=["avg", "boost", "logit"], default=RECIPE_R0["mode"])
    r.add_argument("--k", type=int, default=RECIPE_R0["k"], help="half-window along the tubelet; <0 = whole tubelet")
    r.add_argument("--low", type=float, default=RECIPE_R0["low"])
    r.add_argument("--high", type=float, default=RECIPE_R0["high"])
    r.add_argument("--min-len", type=int, default=RECIPE_R0["min_len"])
    r.add_argument("--gamma", type=float, default=RECIPE_R0["gamma"])
    r.add_argument("--iou", type=float, default=RECIPE_R0["iou"])
    r.add_argument("--max-age", type=int, default=RECIPE_R0["max_age"])
    r.add_argument("--no-backward", action="store_true")
    r.add_argument("--nms", type=float, default=0.0, help="per-frame NMS IoU on the linking pool (0 = off); use ~0.5 for set-prediction heads")
    r.add_argument("--image-size", type=int, default=896, help="square linking canvas (YOLO 896, Def-DETR 800)")
    r.set_defaults(func=cli_rescore)
    c = sub.add_parser("calibrate")
    c.add_argument("--dets-dir", required=True, help="the model's dump to remap")
    c.add_argument("--reference", required=True, help="the frozen source's dump on the same frames")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--gates", type=float, nargs=2, default=[0.3, 0.1])
    c.set_defaults(func=cli_calibrate)
    a = ap.parse_args()
    if getattr(a, "k", None) is not None and a.k < 0:
        a.k = None
    a.func(a)


if __name__ == "__main__":
    main()
