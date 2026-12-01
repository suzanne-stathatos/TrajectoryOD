#!/usr/bin/env python
"""Apply per-frame greedy NMS to a detection dump (predict.py --dump-detections schema: one JSON per clip,
{"image_size":[W,H], "frames":{stem:[[cx,cy,w,h,score],...]}}, boxes normalised to the original image) and
write a dump with the same schema. Class-agnostic, score-ordered, IoU in pixel space (same as predict.py's
ultralytics call iou=0.25 for YOLOv5). Puts the NMS-free Deformable DETR dumps under the
same suppression as the YOLOv5 dumps ("NMS 0.25, as trained": no retraining, NMS on the trained model's output).

  python nms_dump.py --dets-dir D --out-dir O [--iou 0.25] [--workers 16] [--stats-only] [--low 0.1 --high 0.3]
Prints boxes/frame above the two gates before and after.
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np


def nms_keep(arr, thr):
    if arr.shape[0] == 0:
        return np.array([], int)
    x1 = arr[:, 0] - arr[:, 2] / 2; y1 = arr[:, 1] - arr[:, 3] / 2
    x2 = arr[:, 0] + arr[:, 2] / 2; y2 = arr[:, 1] + arr[:, 3] / 2
    area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = np.argsort(-arr[:, 4], kind="stable"); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih; iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[iou < thr]
    return np.array(sorted(keep), int)


def process(task):
    src, dst, thr, low, high, stats_only = task
    payload = json.load(open(src))
    W, H = payload["image_size"]
    n_fr = 0; before = np.zeros(2); after = np.zeros(2); nb = na = 0
    out_frames = {}
    for stem, rows in payload["frames"].items():
        n_fr += 1
        if not rows:
            out_frames[stem] = []
            continue
        arr = np.asarray(rows, float).reshape(-1, 5)
        px = arr.copy(); px[:, [0, 2]] *= W; px[:, [1, 3]] *= H   # IoU is scale-invariant per axis, but keep it in pixels
        keep = nms_keep(px, thr)
        s = arr[:, 4]; before += [(s >= high).sum(), (s >= low).sum()]; nb += len(s)
        ks = s[keep]; after += [(ks >= high).sum(), (ks >= low).sum()]; na += len(keep)
        if not stats_only:
            out_frames[stem] = [rows[i] for i in keep]
    if not stats_only:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"image_size": payload["image_size"], "frames": out_frames}, open(dst, "w"))
    return n_fr, before, after, nb, na


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets-dir", required=True); ap.add_argument("--out-dir", default=None)
    ap.add_argument("--iou", type=float, default=0.25); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--low", type=float, default=0.1); ap.add_argument("--high", type=float, default=0.3)
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()
    files = sorted(Path(a.dets_dir).glob("*.json"))
    if not files:
        sys.exit(f"no dumps in {a.dets_dir}")
    if not a.stats_only:
        assert a.out_dir, "--out-dir required"
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    tasks = [(str(f), (os.path.join(a.out_dir, f.name) if a.out_dir else None), a.iou, a.low, a.high, a.stats_only) for f in files]
    with Pool(a.workers) as p:
        res = p.map(process, tasks, chunksize=max(1, len(tasks) // (a.workers * 4)))
    n_fr = sum(r[0] for r in res); b = sum(r[1] for r in res); af = sum(r[2] for r in res)
    nb = sum(r[3] for r in res); na = sum(r[4] for r in res)
    msg = (f"{len(files)} clips, {n_fr} frames, NMS iou {a.iou}: boxes/frame all {nb/n_fr:.1f} -> {na/n_fr:.1f}; "
           f">={a.high}: {b[0]/n_fr:.2f} -> {af[0]/n_fr:.2f}; >={a.low}: {b[1]/n_fr:.2f} -> {af[1]/n_fr:.2f}")
    print(msg)
    if not a.stats_only:
        json.dump(dict(dets_dir=a.dets_dir, iou=a.iou, n_clips=len(files), n_frames=n_fr, boxes_all=[nb, na],
                       hi=[float(b[0]), float(af[0])], lo=[float(b[1]), float(af[1])]), open(os.path.join(a.out_dir, "_nms_stats.txt"), "w"), indent=1)
        Path(os.path.join(a.out_dir, ".done")).touch()


if __name__ == "__main__":
    main()
