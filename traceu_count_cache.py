#!/usr/bin/env python
"""TRACE-U source-model count cache for ANY domain (it replaces an earlier script that
is hard-wired to CFC22 kenai-channel). Per training window: c_w = number of tracks the trainer's
epoch-1 harvest (pseudo_label_selection.harvest, byte-for-byte the trainer branch) extracts from the FROZEN
SOURCE detector's own detections (a predict.py --dump-detections dir at score 0.001). Keys
"<clip>|<win_offset>" plus the bare "<clip>" when the clip has a single window (both key forms are
read by detector_adapt_train.py --count-target-source source_model). GT, when a gt.txt exists, is
read for the diagnostics block only and never written into the cache.

Windows mirror the trainer: step = --win; a clip shorter than --win is one window at offset 0
covering the whole clip (load_clip_frames); straggler windows < 5 frames are skipped; the last
window is clamped to fit.

  python traceu_count_cache.py --dets-dir <dump>/dets [--dets-dir <dump2>/dets ...] \
      --frames-root $CTC_ROOT/frames --domain Fluo-N2DL-HeLa_adapt \
      --ann-root $CTC_ROOT/annotations_mot --out source_cw_Fluo-N2DL-HeLa_adapt.json
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo_label_selection as RH  # noqa: E402


def trainer_windows(n_files, step):
    out = []
    for win_idx, start in enumerate(range(0, n_files, step)):
        remaining = n_files - start
        if remaining < 5 and win_idx > 0:
            continue
        if start + step > n_files:
            start = max(0, n_files - step)
        out.append(start)
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets-dir", action="append", required=True)
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--domain", required=True, help="domain whose clips the cache serves (frames-root/domain)")
    ap.add_argument("--ann-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=int, default=100)
    ap.add_argument("--image-size", type=int, default=896)
    ap.add_argument("--high", type=float, default=0.3)
    ap.add_argument("--low", type=float, default=0.1)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--min-hits", type=int, default=2)
    ap.add_argument("--stitch-max-gap", type=int, default=30)
    ap.add_argument("--min-len", type=int, default=12)
    a = ap.parse_args()
    RH.CFG.update(image_size=a.image_size, iou=0.01, max_age=a.max_age, min_hits=a.min_hits, angle_gate=180.0,
                  stitch_max_gap=a.stitch_max_gap, stitch_dist_ratio=2.0, stitch_min_component_hits=2,
                  min_len=a.min_len, min_conf=0.0)
    det_paths = {}
    for d in a.dets_dir:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            det_paths[Path(p).stem] = p
    clips = sorted(p.name for p in Path(a.frames_root, a.domain).iterdir() if p.is_dir())
    missing = [c for c in clips if c not in det_paths]
    if missing:
        raise SystemExit(f"no detection dump for clips {missing}")
    cache, recs = {}, []
    for clip in clips:
        n_files = len(list(Path(a.frames_root, a.domain, clip).glob("*.png")) +
                      list(Path(a.frames_root, a.domain, clip).glob("*.jpg")))
        payload = json.load(open(det_paths[clip]))
        stems = sorted(payload["frames"].keys(), key=int)
        assert [int(s) for s in stems] == list(range(len(stems))), clip
        assert len(stems) == n_files, (clip, len(stems), n_files)
        gt_rows = None
        if a.ann_root and os.path.exists(f"{a.ann_root}/{a.domain}/{clip}/gt.txt"):
            gt_rows = RH.load_gt(f"{a.ann_root}/{a.domain}/{clip}/gt.txt")
        offsets = trainer_windows(n_files, a.win)
        for off in offsets:
            n = min(a.win, n_files - off)
            frame_dets = [np.asarray(payload["frames"][stems[off + i]], dtype=np.float64).reshape(-1, 5)
                          for i in range(n)]
            cw = len(RH.harvest(frame_dets, a.high, a.low))
            cache[f"{clip}|{off}"] = int(cw)
            if len(offsets) == 1:
                cache[clip] = int(cw)
            recs.append({"clip": clip, "offset": off, "n_frames": n, "cw": int(cw),
                         "gt": RH.gt_count_window(gt_rows, off, n) if gt_rows is not None else None})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(cache, open(a.out, "w"), indent=0)
    cw = np.array([r["cw"] for r in recs], float)
    rep = {"domain": a.domain, "n_windows": len(recs), "n_clips": len(clips), "gates": [a.high, a.low],
           "mean_cw": round(float(cw.mean()), 3), "cw": {r["clip"] + "|" + str(r["offset"]): r["cw"] for r in recs},
           "cache": a.out}
    gts = [r["gt"] for r in recs if r["gt"] is not None]
    if gts:
        gt = np.array(gts, float)
        rep["mean_gt_unique_ids_per_win"] = round(float(gt.mean()), 3)
        rep["gt_unique_ids"] = {r["clip"] + "|" + str(r["offset"]): r["gt"] for r in recs if r["gt"] is not None}
    json.dump({"report": rep, "windows": recs}, open(a.out.replace(".json", "_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
