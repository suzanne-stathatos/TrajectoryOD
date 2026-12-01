"""Does per-frame NMS shrink the Def-DETR source band [tau_l, tau_h)? Raw dump vs NMS@IoU on the same frames,
same greedy IoU-0.5 GT matching as calibration_metrics.py."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import json, os, sys, glob
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudo_label_selection import load_gt

X = paths.RUNS_ROOT
SETS = {
  "CFC22 Def-DETR":      (f"{X}/unsup_trace_u/ddetr/dets_src_kenai-channel_full", f"{paths.CFC22_ROOT}/annotations_mot/kenai-channel", 10),
  "CFC22 YOLOv5":        (f"{X}/unsup_trace_u/dets_src_kenai-channel",            f"{paths.CFC22_ROOT}/annotations_mot/kenai-channel", 10),
  "AnimalTrack Def-DETR":(f"{X}/calibration/at_ddetr_dumps/source/dets_test",      f"{X}/animaltrack_annotations_mot/test", 0),
  "AnimalTrack YOLOv5":  (f"{X}/calibration/at_yolo_dumps/source/dets_test",       f"{X}/animaltrack_annotations_mot/test", 0),
}
TH, TL = 0.3, 0.1
NMS_IOUS = (0.25, 0.5)

def iou_many(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1]); b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)

def nms(xyxy, thr):
    """xyxy sorted by score desc. Returns keep mask and, for suppressed boxes, the index of the suppressor."""
    n = len(xyxy); keep = np.ones(n, bool); supp_by = np.full(n, -1)
    for i in range(n):
        if not keep[i]: continue
        if i + 1 >= n: break
        ious = iou_many(xyxy[i], xyxy[i+1:])
        hit = np.where((ious >= thr) & keep[i+1:])[0] + i + 1
        keep[hit] = False; supp_by[hit] = i
    return keep, supp_by

def match(xyxy, g):
    used = np.zeros(len(g), bool); tp = np.zeros(len(xyxy), bool)
    if len(g):
        for i in range(len(xyxy)):
            ious = iou_many(xyxy[i], g); ious[used] = -1
            j = int(np.argmax(ious))
            if ious[j] >= 0.5: tp[i] = True; used[j] = True
    return tp

def process_clip(task):
    det_path, ann, auto = task
    clip = os.path.splitext(os.path.basename(det_path))[0]
    payload = json.load(open(det_path)); W, H = payload["image_size"]
    gt = {}
    for fr, tid, x, y, w, h in load_gt(os.path.join(ann, clip, "gt.txt")):
        gt.setdefault(fr - 1, []).append([x, y, x + w, y + h])
    first = min(gt) if gt else 0
    offset = max(0, first - auto) if auto >= 0 else 0
    out = {"n_gt": 0, "n_frames": 0, "raw": [], "nms": {t: [] for t in NMS_IOUS}}
    for stem, rows in payload["frames"].items():
        idx = int(stem)
        if idx < offset: continue
        out["n_frames"] += 1
        g = np.asarray(gt.get(idx, []), float).reshape(-1, 4); out["n_gt"] += len(g)
        if not rows: continue
        d = np.asarray(rows, float).reshape(-1, 5); d = d[np.argsort(-d[:, 4])]
        xyxy = np.stack([(d[:,0]-d[:,2]/2)*W, (d[:,1]-d[:,3]/2)*H, (d[:,0]+d[:,2]/2)*W, (d[:,1]+d[:,3]/2)*H], 1)
        s = d[:, 4]
        out["raw"].append(np.stack([s, match(xyxy, g)], 1))
        for t in NMS_IOUS:
            keep, supp_by = nms(xyxy, t)
            tp = match(xyxy[keep], g)
            # suppressor score for suppressed boxes (to split "dup of confident box" vs "dup of band box")
            sup_s = np.where(keep, np.nan, s[np.maximum(supp_by, 0)])
            out["nms"][t].append((np.stack([s[keep], tp], 1), np.stack([s[~keep], sup_s[~keep]], 1)))
    return out

def stats(s, tp, n_gt, n_fr):
    hi = s >= TH; band = (s >= TL) & (s < TH); pool = s >= TL
    f = lambda m: (m.sum()/n_fr, tp[m].mean() if m.any() else float('nan'))
    return dict(hi=f(hi), band=f(band), pool=f(pool), band_share=band.sum()/max(pool.sum(),1),
                rec_hi=tp[hi].sum()/n_gt, rec_pool=tp[pool].sum()/n_gt)

def fmt(st):
    return (f"{st['hi'][0]:6.2f}/{st['hi'][1]:.3f} | {st['band'][0]:6.2f}/{st['band'][1]:.3f} | "
            f"{st['pool'][0]:6.2f}/{st['pool'][1]:.3f} | {st['band_share']:.2f} | {st['rec_hi']:.3f}->{st['rec_pool']:.3f}")

if __name__ == "__main__":
    for name, (dd, ann, auto) in SETS.items():
        files = sorted(glob.glob(os.path.join(dd, "*.json")))
        if not files: print(name, "NO DUMP"); continue
        with Pool(16) as p: res = p.map(process_clip, [(f, ann, auto) for f in files])
        n_gt = sum(r["n_gt"] for r in res); n_fr = sum(r["n_frames"] for r in res)
        raw = np.concatenate([a for r in res for a in r["raw"]])
        print(f"\n### {name}: {len(files)} clips, {n_fr} frames, {n_gt} GT ({n_gt/n_fr:.2f}/frame), raw boxes/frame {len(raw)/n_fr:.1f}")
        print("row | >=0.3 /fr/P | band /fr/P | >=0.1 /fr/P | band share | recall >=0.3 -> >=0.1")
        print("raw      |", fmt(stats(raw[:,0], raw[:,1].astype(bool), n_gt, n_fr)))
        for t in NMS_IOUS:
            kept = np.concatenate([a for r in res for a, _ in r["nms"][t]])
            sup = np.concatenate([b for r in res for _, b in r["nms"][t]])
            print(f"NMS@{t}  |", fmt(stats(kept[:,0], kept[:,1].astype(bool), n_gt, n_fr)))
            sb = (sup[:,0] >= TL) & (sup[:,0] < TH)   # suppressed boxes that were in the band
            raw_band = ((raw[:,0] >= TL) & (raw[:,0] < TH)).sum()
            by_hi = (sup[sb,1] >= TH).mean() if sb.any() else float('nan')
            sh = sup[:,0] >= TH
            print(f"   suppressed: band boxes {sb.sum()/n_fr:.2f}/fr = {sb.sum()/max(raw_band,1):.1%} of raw band; "
                  f"{by_hi:.1%} of those sit under a box >=0.3 (rest under another band box); "
                  f">=0.3 boxes suppressed {sh.sum()/n_fr:.2f}/fr")
