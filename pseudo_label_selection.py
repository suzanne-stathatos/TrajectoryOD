#!/usr/bin/env python
"""Offline, exact replay of the trainer's pseudo-label selection (detector_adapt_train.py)
on a predict.py --dump-detections dir, for a ladder of ByteTrack (high, low) gates.
`harvest()` is the function the other scripts import: it returns the selected tracks of a window.

Per window of `win_len` frames starting at local offset o:
  for each frame: keep dets with score >= low (the trainer's pool floor is
  conf_threshold = low_thresh), cxcywh-normalized -> xyxy * image_size, drop
  boxes with w<=1 or h<=1 or non-finite, tracker.update(boxes, scores, local_idx)
  tracker.finalize(); tracker.stitch_tracklets(max_gap, dist_ratio, min_component_hits)
  track_detections = tracker.get_track_consistent_detections()
  drop tracks with len(dets) < pseudo_min_track_length, mean conf < pseudo_min_track_conf
  n_tracks = len(track_detections)
GT per window mirrors get_fish_count_from_mot(gt, max_frames, frame_offset):
  unique MOT ids with 1-indexed frame in [o+1, o+win_len].

Window modes:
  single : one window at --offset, with the trainer's fallback to offset 0 when
           offset + win_len > n_frames (load_clip_frames, detector_adapt_train.py ~4097-4101);
           with --auto-offset N the per-clip offset instead mirrors
           compute_auto_frame_offset (detector_adapt_train.py:441-475): offset =
           max(0, first_0idx_GT_frame - N), clipped so offset + win_len <= n_total,
           0 for clips without GT — the cfc22_yolo harvest unit (--auto-frame-offset 10)
  tiled  : o = 0, win_len, 2*win_len, ... while o + win_len <= n_frames
"""
import paths  # site paths, set in paths.sh at the repository root
import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracker.tracking_utils import TrackManager  # noqa: E402

# Globals filled from args in main() so Pool workers inherit them (fork start method).
CFG = {}


def load_gt(gt_path):
    """MOT gt.txt -> list of (frame_1idx, track_id, x, y, w, h) in ORIGINAL pixels."""
    rows = []
    gt_path = Path(gt_path)
    if not gt_path.exists():
        return rows
    with open(gt_path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) >= 6:
                rows.append((int(p[0]), int(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])))
    return rows


def gt_count_window(gt_rows, offset, win_len):
    """== get_fish_count_from_mot(gt, max_frames=win_len, frame_offset=offset)."""
    lo, hi = offset + 1, offset + win_len
    return len({tid for (fr, tid, *_r) in gt_rows if lo <= fr <= hi})


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def harvest(frame_dets, high, low):
    """frame_dets: list over local frames of np.ndarray [N,5] (cx,cy,w,h,score normalized).
    Returns dict track_id -> list of (frame_idx, box_xyxy_imgsize, score) after all filters."""
    image_size = CFG["image_size"]
    tracker = TrackManager(frame_width=image_size, frame_height=image_size,
                           high_thresh=high, low_thresh=low,
                           iou_threshold=CFG["iou"], max_age=CFG["max_age"],
                           min_hits=CFG["min_hits"], angle_gate_threshold=CFG["angle_gate"],
                           tracker_type="bytetrack",
                           record_gap_rehits=CFG.get("record_gap_rehits", False))
    for frame_idx, arr in enumerate(frame_dets):
        if arr.shape[0] > 0:
            arr = arr[arr[:, 4] >= low]  # pool floor == low_thresh (conf_threshold at inference)
        if arr.shape[0] > 0:
            cx, cy, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)
            boxes[:, [0, 2]] *= image_size
            boxes[:, [1, 3]] *= image_size
            scores = arr[:, 4].astype(np.float32)
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            valid = (widths > 1) & (heights > 1) & np.isfinite(boxes).all(axis=1)
            boxes, scores = boxes[valid], scores[valid]
            tracker.update(boxes, scores, frame_idx)
        else:
            tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx)
    tracker.finalize()
    tracker.stitch_tracklets(CFG["stitch_max_gap"], CFG["stitch_dist_ratio"],
                             CFG["stitch_min_component_hits"])
    track_detections = tracker.get_track_consistent_detections()
    min_len, min_conf = CFG["min_len"], CFG["min_conf"]
    if min_len > 1 or min_conf > 0.0:
        kept = {}
        for tid, dets in track_detections.items():
            if len(dets) < min_len:
                continue
            avg_conf = float(np.mean([s for _, _, s in dets])) if dets else 0.0
            if avg_conf < min_conf:
                continue
            kept[tid] = dets
        track_detections = kept
    return track_detections


def gt_coverage(track_detections, gt_rows, offset, win_len, orig_w, orig_h, iou_thr=0.3):
    """Fraction of GT tracks in the window with >=1 harvested det at IoU>=thr in some frame."""
    image_size = CFG["image_size"]
    lo, hi = offset + 1, offset + win_len
    sx, sy = image_size / orig_w, image_size / orig_h
    gt_by_tid = defaultdict(list)  # tid -> [(local_frame, xyxy_imgsize)]
    for fr, tid, x, y, w, h in gt_rows:
        if lo <= fr <= hi:
            gt_by_tid[tid].append((fr - 1 - offset, (x * sx, y * sy, (x + w) * sx, (y + h) * sy)))
    if not gt_by_tid:
        return None, 0
    det_by_frame = defaultdict(list)
    for tid, dets in track_detections.items():
        for fidx, box, _s in dets:
            det_by_frame[int(fidx)].append(box)
    covered = 0
    for tid, items in gt_by_tid.items():
        hit = False
        for fidx, gbox in items:
            for pbox in det_by_frame.get(fidx, []):
                if iou_xyxy(gbox, pbox) >= iou_thr:
                    hit = True
                    break
            if hit:
                break
        covered += int(hit)
    return covered, len(gt_by_tid)


def auto_frame_offset(gt_rows, frames_before, win_len, total_frames):
    """Mirror compute_auto_frame_offset/get_first_track_frame (detector_adapt_train.py:418-475):
    first GT frame is 0-indexed (gt.txt frame - 1); no GT -> 0; clip to fit win_len."""
    if not gt_rows:
        return 0
    first_0idx = min(fr for (fr, *_r) in gt_rows) - 1
    offset = max(0, first_0idx - frames_before)
    if offset + win_len > total_frames:
        offset = max(0, total_frames - win_len)
    return offset


def process_clip(task):
    (clip_name, det_path, gt_path, mode, offset, win_len, pairs, do_cov, auto_offset) = task
    payload = json.load(open(det_path))
    orig_w, orig_h = payload["image_size"]
    stems = sorted(payload["frames"].keys(), key=int)
    n_frames = len(stems)
    # contiguity check: dumps of full clips should be 0..n-1
    nums = [int(s) for s in stems]
    assert nums == list(range(nums[0], nums[0] + n_frames)), f"non-contiguous stems in {clip_name}"
    base = nums[0]  # 0 for full-clip dumps; == dump offset for windowed dumps
    gt_rows = load_gt(gt_path)
    if mode == "single":
        n_total = base + n_frames
        if auto_offset is not None:
            windows = [auto_frame_offset(gt_rows, auto_offset, win_len, n_total)]
        else:
            # trainer fallback (load_clip_frames): offset applies only if offset+win_len <= n_total
            o = offset if (offset > 0 and offset + win_len <= n_total) else 0
            windows = [o]
    else:
        windows = list(range(0, (base + n_frames) - win_len + 1, win_len))
    out = []
    for o in windows:
        # local frame i of the window = absolute frame index o+i = stem (o+i) ; for windowed dumps base>0
        idxs = [o + i - base for i in range(win_len)]
        if idxs[0] < 0 or idxs[-1] >= n_frames:
            continue  # window not covered by dump
        frame_dets = [np.asarray(payload["frames"][stems[i]], dtype=np.float64).reshape(-1, 5) for i in idxs]
        n_gt = gt_count_window(gt_rows, o, win_len)
        rec = {"clip": clip_name, "offset": o, "n_gt": n_gt, "gates": {}}
        for (hi, lo) in pairs:
            t0 = time.time()
            td = harvest(frame_dets, hi, lo)
            n_tracks = len(td)
            g = {"n_tracks": n_tracks, "sec": round(time.time() - t0, 2)}
            if do_cov:
                cov, ngt = gt_coverage(td, gt_rows, o, win_len, orig_w, orig_h)
                g["gt_covered"] = cov
                g["gt_total"] = ngt
            rec["gates"][f"{hi:g}/{lo:g}"] = g
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets-dir", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--mode", choices=["single", "tiled"], required=True)
    ap.add_argument("--offset", type=int, default=50)
    ap.add_argument("--auto-offset", type=int, default=None,
                    help="single mode: per-clip GT-anchored offset (mirror of --auto-frame-offset N)")
    ap.add_argument("--win-len", type=int, default=100)
    ap.add_argument("--pairs", required=True, help="comma list of high:low, e.g. 0.3:0.1,0.5:0.167")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--clips-file", type=str, default=None,
                    help="optional newline list of clip names to restrict to (e.g. kenai-train first 60)")
    # --- selection parameters ---
    ap.add_argument("--image-size", type=int, default=1008, help="trainer square (YOLO 896, Def-DETR 800)")
    ap.add_argument("--iou", type=float, default=0.01)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--min-hits", type=int, default=2)
    ap.add_argument("--angle-gate", type=float, default=180.0)
    ap.add_argument("--stitch-max-gap", type=int, default=30)
    ap.add_argument("--stitch-dist-ratio", type=float, default=2.0)
    ap.add_argument("--stitch-min-component-hits", type=int, default=2)
    ap.add_argument("--min-len", type=int, default=12, help="--pseudo-min-track-length")
    ap.add_argument("--min-conf", type=float, default=0.0, help="--pseudo-min-track-conf")
    ap.add_argument("--record-gap-rehits", action="store_true",
                    help="TrackManager opt-in: record the first re-detection after a gap (--harvest-record-gap-rehits)")
    ap.add_argument("--frames-root", type=str, default=f"{paths.CFC22_ROOT}/frames/cfc++")
    ap.add_argument("--ann-root", type=str, default=f"{paths.CFC22_ROOT}/annotations_mot")
    args = ap.parse_args()

    CFG.update(image_size=args.image_size, iou=args.iou, max_age=args.max_age,
               min_hits=args.min_hits, angle_gate=args.angle_gate,
               stitch_max_gap=args.stitch_max_gap, stitch_dist_ratio=args.stitch_dist_ratio,
               stitch_min_component_hits=args.stitch_min_component_hits,
               min_len=args.min_len, min_conf=args.min_conf)

    pairs = []
    for tok in args.pairs.split(","):
        h, l = tok.split(":")
        pairs.append((float(h), float(l)))
    det_files = sorted(Path(args.dets_dir).glob("*.json"))
    if args.clips_file:
        keep = {ln.strip() for ln in open(args.clips_file) if ln.strip()}
        det_files = [dp for dp in det_files if dp.stem in keep]
    if args.limit:
        det_files = det_files[: args.limit]
    ann_root = Path(args.ann_root)
    tasks = []
    for dp in det_files:
        clip = dp.stem
        gt = ann_root / args.domain / clip / "gt.txt"
        tasks.append((clip, str(dp), gt, args.mode, args.offset, args.win_len, pairs, args.coverage,
                      args.auto_offset))
    t0 = time.time()
    with Pool(args.workers) as pool:
        results = [r for chunk in pool.imap_unordered(process_clip, tasks) for r in chunk]
    results.sort(key=lambda r: (r["clip"], r["offset"]))
    elapsed = time.time() - t0

    # aggregate
    summary = {}
    for (hi, lo) in pairs:
        key = f"{hi:g}/{lo:g}"
        nt = np.array([r["gates"][key]["n_tracks"] for r in results], dtype=float)
        ng = np.array([r["n_gt"] for r in results], dtype=float)
        pos = ng > 0
        s = {
            "high": hi, "low": lo,
            "n_windows": int(len(nt)),
            "n_windows_gt_pos": int(pos.sum()),
            "mean_tracks": float(nt.mean()),
            "mean_gt": float(ng.mean()),
            "abs_err": float(abs(nt.mean() - ng.mean())),
            "surplus": bool(nt.mean() >= ng.mean()),
            "mean_abs_err_per_window": float(np.abs(nt - ng).mean()),
            "frac_tracks_ge_gt": float((nt >= ng).mean()),
            "frac_tracks_ge_gt_gtpos": float((nt[pos] >= ng[pos]).mean()) if pos.any() else None,
            "frac_zero_tracks_gtpos": float((nt[pos] == 0).mean()) if pos.any() else None,
            "frac_zero_tracks_all": float((nt == 0).mean()),
            "median_tracks": float(np.median(nt)),
            "p90_tracks": float(np.percentile(nt, 90)),
            "sec_total": float(sum(r["gates"][key]["sec"] for r in results)),
        }
        if args.coverage:
            cov = sum(r["gates"][key]["gt_covered"] or 0 for r in results)
            tot = sum(r["gates"][key]["gt_total"] for r in results)
            s["gt_coverage_iou03"] = (cov / tot) if tot else None
            s["gt_tracks_total"] = tot
        summary[key] = s

    out = {"domain": args.domain, "dets_dir": args.dets_dir, "mode": args.mode, "offset": args.offset,
           "auto_offset": args.auto_offset, "win_len": args.win_len,
           "params": {"trk": {"iou_threshold": args.iou, "max_age": args.max_age,
                              "min_hits": args.min_hits, "angle_gate_threshold": args.angle_gate,
                              "tracker_type": "bytetrack"},
                      "stitch": {"max_gap": args.stitch_max_gap, "dist_ratio": args.stitch_dist_ratio,
                                 "min_component_hits": args.stitch_min_component_hits},
                      "min_len": args.min_len, "min_conf": args.min_conf,
                      "record_gap_rehits": args.record_gap_rehits,
                      "image_size": args.image_size},
           "elapsed_sec": elapsed, "summary": summary, "per_window": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)

    # markdown table
    cols = ["high", "low", "n_windows", "mean_tracks", "mean_gt", "abs_err", "frac_tracks_ge_gt", "frac_zero_tracks_gtpos", "median_tracks", "p90_tracks"]
    if args.coverage:
        cols.append("gt_coverage_iou03")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for key, s in summary.items():
        vals = []
        for c in cols:
            v = s[c]
            vals.append(f"{v:.4g}" if isinstance(v, float) else ("-" if v is None else str(v)))
        lines.append("| " + " | ".join(vals) + " |")
    md = "\n".join(lines)
    with open(str(args.out).replace(".json", ".md"), "w") as f:
        f.write(f"# {args.domain} mode={args.mode} offset={args.offset} win={args.win_len} windows={len(results)}\n\n{md}\n")
    print(md)
    print(f"elapsed {elapsed:.0f}s")


if __name__ == "__main__":
    main()
