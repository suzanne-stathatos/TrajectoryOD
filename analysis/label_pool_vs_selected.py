"""Box-level precision/recall of the self-training pool (every source box >= tau_l) and of the
persistence-selected pseudo-labels (boxes in trajectories of >= 12 frames), on the first training
window of each target clip. Reuses pseudo_label_selection.harvest (the trainer's selection branch)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import pseudo_label_selection as RH

def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a)[:, None, :]; b = np.asarray(b)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return inter / np.maximum(ua, 1e-9)

def match(preds, scores, gts, thr):
    """greedy one-to-one, predictions in descending score; returns n_tp."""
    if len(preds) == 0 or len(gts) == 0:
        return 0
    M = iou_mat(preds, gts)
    used, tp = set(), 0
    for i in np.argsort(-np.asarray(scores)):
        row = M[i].copy()
        for j in used:
            row[j] = -1
        j = int(np.argmax(row))
        if row[j] >= thr:
            used.add(j); tp += 1
    return tp

def run(name, dets_dir, ann_root, domain, image_size, offset=None, auto_offset=None, win_len=100, low=0.1, high=0.3):
    RH.CFG.update(image_size=image_size, iou=0.01, max_age=30, min_hits=2, angle_gate=180.0,
                  stitch_max_gap=30, stitch_dist_ratio=2.0, stitch_min_component_hits=2,
                  min_len=12, min_conf=0.0, record_gap_rehits=False)
    tot = {k: 0 for k in ["frames", "gt", "pool", "sel", "hi"]}
    tp = {(s, t): 0 for s in ["pool", "sel", "hi"] for t in (0.3, 0.5)}
    nwin = 0
    for dp in sorted(Path(dets_dir).glob("*.json")):
        payload = json.load(open(dp))
        ow, oh = payload["image_size"]
        stems = sorted(payload["frames"].keys(), key=int)
        nums = [int(s) for s in stems]; base, nf = nums[0], len(stems)
        gt_rows = RH.load_gt(Path(ann_root) / domain / dp.stem / "gt.txt")
        n_total = base + nf
        if auto_offset is not None:
            o = RH.auto_frame_offset(gt_rows, auto_offset, win_len, n_total)
        else:
            o = offset if (offset and offset > 0 and offset + win_len <= n_total) else 0
        idxs = [o + i - base for i in range(win_len)]
        if idxs[0] < 0 or idxs[-1] >= nf:
            continue
        nwin += 1
        fd = [np.asarray(payload["frames"][stems[i]], dtype=np.float64).reshape(-1, 5) for i in idxs]
        td = RH.harvest(fd, high, low)
        sel_by_f = {}
        for tid, dets in td.items():
            for f, box, s in dets:
                sel_by_f.setdefault(int(f), []).append((tuple(box), float(s)))
        S = image_size; sx, sy = S / ow, S / oh
        gt_by_f = {}
        for fr, tid, x, y, w, h in gt_rows:
            if o + 1 <= fr <= o + win_len:
                gt_by_f.setdefault(fr - 1 - o, []).append((x * sx, y * sy, (x + w) * sx, (y + h) * sy))
        for f in range(win_len):
            arr = fd[f]
            arr = arr[arr[:, 4] >= low] if arr.shape[0] else arr
            if arr.shape[0]:
                cx, cy, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
                b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * S
                ok = ((b[:, 2] - b[:, 0]) > 1) & ((b[:, 3] - b[:, 1]) > 1) & np.isfinite(b).all(1)
                b, sc = b[ok], arr[ok, 4]
            else:
                b, sc = np.zeros((0, 4)), np.zeros((0,))
            g = gt_by_f.get(f, [])
            sb = [x[0] for x in sel_by_f.get(f, [])]; ss = [x[1] for x in sel_by_f.get(f, [])]
            hi = sc >= high
            tot["frames"] += 1; tot["gt"] += len(g); tot["pool"] += len(b); tot["sel"] += len(sb); tot["hi"] += int(hi.sum())
            for t in (0.3, 0.5):
                tp[("pool", t)] += match(b, sc, g, t)
                tp[("sel", t)] += match(sb, ss, g, t)
                tp[("hi", t)] += match(b[hi], sc[hi], g, t)
    out = dict(name=name, windows=nwin, gt_per_frame=tot["gt"] / tot["frames"])
    print(f"== {name}: {nwin} windows, GT {tot['gt']/tot['frames']:.2f} boxes/frame")
    for s, lab in [("hi", ">= tau_h"), ("pool", "pool >= tau_l (self-training labels)"), ("sel", "selected, L>=12 (persistence labels)")]:
        for t in (0.3, 0.5):
            P = tp[(s, t)] / max(tot[s], 1); R = tp[(s, t)] / max(tot["gt"], 1)
            print(f"   {lab:40s} IoU {t}: {tot[s]/tot['frames']:6.2f} boxes/fr  P {P:.3f}  R {R:.3f}")
            out[f"{s}_{t}"] = dict(per_frame=tot[s] / tot["frames"], P=P, R=R)
    return out

D = f"{paths.RUNS_ROOT}/calibration"
U = f"{paths.RUNS_ROOT}/unsup_trace_u"
A = f"{paths.ANIMALTRACK_ROOT}/annotations_mot"
C = f"{paths.CFC22_ROOT}/annotations_mot"
jobs = {
 "cfc22_yolo":  dict(dets_dir=f"{U}/dets_src_kenai-channel", ann_root=C, domain="kenai-channel", image_size=896, auto_offset=10),
 "cfc22_ddetr": dict(dets_dir=f"{U}/ddetr/dets_src_kenai-channel_full", ann_root=C, domain="kenai-channel", image_size=800, auto_offset=10),
 "at_yolo":     dict(dets_dir=f"{D}/at_yolo_dumps/source/dets_test", ann_root=A, domain="test", image_size=640, offset=0),
 "at_ddetr":    dict(dets_dir=f"{D}/at_ddetr_dumps/source/dets_test", ann_root=A, domain="test", image_size=800, offset=0),
}
# usage: python label_pool_vs_selected.py {cfc22_yolo,cfc22_ddetr,at_yolo,at_ddetr} <out_dir>
which = sys.argv[1]
res = run(which, **jobs[which])
json.dump(res, open(f"{sys.argv[2]}/label_pool_vs_selected_{which}.json", "w"), indent=1)
