#!/usr/bin/env python3
"""
Convert Cell Tracking Challenge (CTC) 2D datasets into the CFC22 MOT layout, under the
inductive target split:

    target-adapt (unlabelled)  = the CTC *test* sequences 01/02   -> domain {DS}_adapt
    target-test  (labelled)    = the CTC *training* sequences 01/02 -> domain {DS}_eval
    transductive variant       = all four                          -> domain {DS}_all (symlinks)
    source (SIM+ only)         = both training sequences           -> domain {DS}_src + a YOLO dataset

Labels: track IDs from GT/TRA markers (present on EVERY frame), boxes from the ST/SEG silver-truth
masks (every frame) matched to the markers by overlap; GT/SEG where no ST exists (SIM+). The March
2026 converter read GT/SEG, which is sparse (2-30 frames per sequence) -- that is why it was redone.

Frames: 16-bit/8-bit TIFF -> 8-bit PNG with ONE percentile stretch (p0.5-p99.8) fitted per sequence on
sampled frames. Frame files are 0-indexed ({i}.png); gt.txt frames and track ids are 1-indexed,
as load_mot_annotations expects.

Layout written under --root (default $CTC_ROOT):
    raw/{DS}/{01,02,01_GT,01_ST,...}        (CTC training zip, downloaded with --download)
    raw_test/{DS}/{01,02}                   (CTC test zip, frames only)
    frames/{domain}/{clip}/{i}.png
    annotations_mot/{domain}/{clip}/gt.txt  (labelled clips only)
    yolo_datasets/{DS}/{images,labels}/{train,val} + data.yaml   (for --yolo datasets)
    stats_{DS}.json

Usage:
    python setup/setup_CTC.py --datasets Fluo-N2DL-HeLa Fluo-N2DH-GOWT1 PhC-C2DL-PSC
    python setup/setup_CTC.py --datasets Fluo-N2DH-SIM+ --yolo        # source domain + YOLO dataset
    python setup/setup_CTC.py --datasets BF-C2DL-HSC --download        # fetch train+test zips first
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import argparse
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

CTC_TRAIN_URL = "https://data.celltrackingchallenge.net/training-datasets/{ds}.zip"
CTC_TEST_URL = "https://data.celltrackingchallenge.net/test-datasets/{ds}.zip"
STRETCH_P = (0.5, 99.8)


def download(url: str, dest: Path, extract_to: Path):
    if extract_to.exists():
        print(f"  [skip] {extract_to} exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)
    with zipfile.ZipFile(dest) as zf:
        zf.extractall(extract_to.parent)
    dest.unlink()


def fit_stretch(frame_paths):
    idx = np.linspace(0, len(frame_paths) - 1, min(12, len(frame_paths))).astype(int)
    sample = np.concatenate([np.array(Image.open(frame_paths[i])).ravel() for i in idx])
    lo, hi = np.percentile(sample, STRETCH_P)
    if hi <= lo:
        hi = lo + 1
    return float(lo), float(hi)


def to_png(src: Path, dst: Path, lo: float, hi: float):
    a = np.array(Image.open(src)).astype(np.float32)
    a = np.clip((a - lo) / (hi - lo), 0, 1) * 255
    Image.fromarray(a.astype(np.uint8), mode="L").save(dst, compress_level=3)


def bbox_of(mask_bool):
    ys, xs = np.nonzero(mask_bool)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def frame_boxes(tra_path: Path, seg_path):
    """-> list of (track_id, x, y, w, h). IDs from TRA markers; boxes from the SEG/ST mask whose
    label overlaps the marker most, unless that label is claimed by several markers (merged
    segmentation), in which case each such marker keeps its own bbox."""
    tra = np.array(Image.open(tra_path))
    ids = [int(i) for i in np.unique(tra) if i != 0]
    if seg_path is None or not Path(seg_path).exists():
        return [(i,) + bbox_of(tra == i) for i in ids]
    seg = np.array(Image.open(seg_path))
    claim = {}
    choice = {}
    for i in ids:
        labs, cnt = np.unique(seg[tra == i], return_counts=True)
        keep = labs != 0
        labs, cnt = labs[keep], cnt[keep]
        if len(labs) == 0:
            choice[i] = None
            continue
        best = int(labs[np.argmax(cnt)])
        choice[i] = best
        claim.setdefault(best, []).append(i)
    out = []
    for i in ids:
        lab = choice[i]
        if lab is None or len(claim[lab]) > 1:
            out.append((i,) + bbox_of(tra == i))
        else:
            out.append((i,) + bbox_of(seg == lab))
    return out


def convert_sequence(frames_dir: Path, out_frames: Path, gt_dir, st_dir, out_gt, stats):
    frame_paths = sorted(frames_dir.glob("t*.tif"))
    if not frame_paths:
        raise SystemExit(f"no frames in {frames_dir}")
    out_frames.mkdir(parents=True, exist_ok=True)
    lo, hi = fit_stretch(frame_paths)
    w, h = Image.open(frame_paths[0]).size
    n_obj, sizes = 0, []
    gt_lines = []
    for i, fp in enumerate(frame_paths):
        dst = out_frames / f"{i}.png"
        if not dst.exists():
            to_png(fp, dst, lo, hi)
        if gt_dir is not None:
            tra = gt_dir / "TRA" / f"man_track{i:03d}.tif"
            seg = (st_dir / "SEG" / f"man_seg{i:03d}.tif") if st_dir is not None else None
            if seg is None or not seg.exists():
                seg = gt_dir / "SEG" / f"man_seg{i:03d}.tif"
            for (tid, x, y, bw, bh) in frame_boxes(tra, seg):
                gt_lines.append(f"{i + 1},{tid},{x:.3f},{y:.3f},{bw:.3f},{bh:.3f},1.0,-1,-1,-1\n")
                sizes.append((bw, bh))
                n_obj += 1
    if out_gt is not None:
        out_gt.parent.mkdir(parents=True, exist_ok=True)
        out_gt.write_text("".join(gt_lines))
    per_frame = np.bincount(np.array([int(l.split(",")[0]) for l in gt_lines]) - 1, minlength=len(frame_paths)) \
        if gt_lines else np.zeros(len(frame_paths), int)
    st = {"frames": len(frame_paths), "size": [w, h], "stretch": [lo, hi], "n_boxes": n_obj,
          "objs_per_frame": [int(per_frame.min()), float(np.median(per_frame)), int(per_frame.max())] if gt_lines else None,
          "box_wh_median": [float(np.median([s[0] for s in sizes])), float(np.median([s[1] for s in sizes]))] if sizes else None,
          "n_tracks": len({l.split(",")[1] for l in gt_lines})}
    stats[out_frames.name] = st
    print(f"  {out_frames.name}: {st}")


def write_yolo(root: Path, ds: str, clips, val_frac=0.2):
    """YOLO dataset from the labelled clips: last val_frac of each clip's frames is val."""
    ydir = root / "yolo_datasets" / ds
    for split in ("train", "val"):
        (ydir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ydir / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "val": 0}
    for (frames_dir, gt_path) in clips:
        gt = np.loadtxt(gt_path, delimiter=",").reshape(-1, 10)
        frames = sorted(frames_dir.glob("*.png"), key=lambda p: int(p.stem))
        w, h = Image.open(frames[0]).size
        n_val = int(round(len(frames) * val_frac))
        for k, fp in enumerate(frames):
            split = "val" if k >= len(frames) - n_val else "train"
            name = f"{frames_dir.name}_{int(fp.stem):04d}"
            dst = ydir / "images" / split / f"{name}.png"
            if not dst.exists():
                os.symlink(fp.resolve(), dst)
            rows = gt[gt[:, 0] == int(fp.stem) + 1]
            with open(ydir / "labels" / split / f"{name}.txt", "w") as f:
                for r in rows:
                    cx, cy = (r[2] + r[4] / 2) / w, (r[3] + r[5] / 2) / h
                    f.write(f"0 {cx:.6f} {cy:.6f} {r[4] / w:.6f} {r[5] / h:.6f}\n")
            n[split] += 1
    (ydir / "data.yaml").write_text(
        f"path: {ydir}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['cell']\n")
    print(f"  YOLO dataset {ydir}: {n}")


def write_src_split(root: Path, ds: str, clips, val_frac=0.2):
    """Temporal hold-out for SOURCE training of the clip-based trainers (Def-DETR):
    domains {DS}_srctrain (first 1-val_frac of each labelled clip) and {DS}_srcval (the last
    val_frac, as its own clip '<clip>_val'), frames renumbered from 0 and gt.txt frames shifted."""
    for (frames_dir, gt_path) in clips:
        gt = np.loadtxt(gt_path, delimiter=",").reshape(-1, 10)
        frames = sorted(frames_dir.glob("*.png"), key=lambda p: int(p.stem))
        n_val = int(round(len(frames) * val_frac))
        cut = len(frames) - n_val
        for dom, name, sel, shift in (("srctrain", frames_dir.name, frames[:cut], 0),
                                      ("srcval", frames_dir.name + "_val", frames[cut:], cut)):
            fd = root / "frames" / f"{ds}_{dom}" / name
            ad = root / "annotations_mot" / f"{ds}_{dom}" / name
            fd.mkdir(parents=True, exist_ok=True)
            ad.mkdir(parents=True, exist_ok=True)
            for fp in sel:
                dst = fd / f"{int(fp.stem) - shift}.png"
                if not dst.exists():
                    os.symlink(fp.resolve(), dst)
            rows = gt[(gt[:, 0] - 1 >= shift) & (gt[:, 0] - 1 < shift + len(sel))]
            with open(ad / "gt.txt", "w") as f:
                for r in rows:
                    f.write(f"{int(r[0]) - shift},{int(r[1])},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f},{r[5]:.3f},1.0,-1,-1,-1\n")
            print(f"  {ds}_{dom}/{name}: {len(sel)} frames, {len(rows)} boxes")


def write_tiles(root: Path, ds: str, cols: int, rows: int, domains=("eval", "adapt")):
    """Spatial tiling: every clip of {DS}_{dom} becomes
    cols×rows tile-clips '<clip>_r{r}c{c}' under {DS}_t{cols}x{rows}_{dom}, cropped from the already
    stretched 8-bit PNGs (identical intensity mapping). GT boxes are assigned to the tile holding
    their centre and clipped to the tile; frame indices and track ids are unchanged.
    {DS}_t{cols}x{rows}_all = symlinks to all tile-clips of eval + adapt (transductive variant)."""
    tag = f"t{cols}x{rows}"
    made = {}
    for dom in domains:
        src_f = root / "frames" / f"{ds}_{dom}"
        if not src_f.exists():
            continue
        for clip_dir in sorted(p for p in src_f.iterdir() if p.is_dir()):
            frames = sorted(clip_dir.glob("*.png"), key=lambda p: int(p.stem))
            W, H = Image.open(frames[0]).size
            xs = [round(c * W / cols) for c in range(cols + 1)]
            ys = [round(r * H / rows) for r in range(rows + 1)]
            gt_path = root / "annotations_mot" / f"{ds}_{dom}" / clip_dir.name / "gt.txt"
            gt = np.loadtxt(gt_path, delimiter=",").reshape(-1, 10) if gt_path.exists() else None
            for r in range(rows):
                for c in range(cols):
                    x0, x1, y0, y1 = xs[c], xs[c + 1], ys[r], ys[r + 1]
                    name = f"{clip_dir.name}_r{r}c{c}"
                    out_f = root / "frames" / f"{ds}_{tag}_{dom}" / name
                    out_f.mkdir(parents=True, exist_ok=True)
                    for fp in frames:
                        dst = out_f / fp.name
                        if not dst.exists():
                            Image.open(fp).crop((x0, y0, x1, y1)).save(dst, compress_level=3)
                    n_boxes = 0
                    if gt is not None:
                        cx, cy = gt[:, 2] + gt[:, 4] / 2, gt[:, 3] + gt[:, 5] / 2
                        sel = gt[(cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)].copy()
                        bx0, by0 = np.maximum(sel[:, 2], x0), np.maximum(sel[:, 3], y0)
                        bx1, by1 = np.minimum(sel[:, 2] + sel[:, 4], x1), np.minimum(sel[:, 3] + sel[:, 5], y1)
                        out_a = root / "annotations_mot" / f"{ds}_{tag}_{dom}" / name
                        out_a.mkdir(parents=True, exist_ok=True)
                        with open(out_a / "gt.txt", "w") as f:
                            for k in range(len(sel)):
                                f.write(f"{int(sel[k, 0])},{int(sel[k, 1])},{bx0[k] - x0:.3f},{by0[k] - y0:.3f},"
                                        f"{bx1[k] - bx0[k]:.3f},{by1[k] - by0[k]:.3f},1.0,-1,-1,-1\n")
                        n_boxes = len(sel)
                    made[(dom, name)] = (x1 - x0, y1 - y0, len(frames), n_boxes)
            print(f"  {ds}_{tag}_{dom}/{clip_dir.name}: {cols}x{rows} tiles of {xs[1]-xs[0]}x{ys[1]-ys[0]} px, "
                  f"{len(frames)} frames" + (f", {len(gt)} boxes -> {sum(v[3] for (d, n), v in made.items() if d == dom and n.startswith(clip_dir.name))} on tiles" if gt is not None else ""))
    all_f, all_a = root / "frames" / f"{ds}_{tag}_all", root / "annotations_mot" / f"{ds}_{tag}_all"
    all_f.mkdir(parents=True, exist_ok=True)
    all_a.mkdir(parents=True, exist_ok=True)
    for (dom, name) in made:
        src = root / "frames" / f"{ds}_{tag}_{dom}" / name
        if not (all_f / name).exists():
            os.symlink(src.resolve(), all_f / name)
        gt = root / "annotations_mot" / f"{ds}_{tag}_{dom}" / name / "gt.txt"
        if gt.exists():
            (all_a / name).mkdir(exist_ok=True)
            if not (all_a / name / "gt.txt").exists():
                os.symlink(gt.resolve(), all_a / name / "gt.txt")
    print(f"  {ds}_{tag}_all: {len(made)} tile-clips")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(paths.CTC_ROOT))
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--download", action="store_true", help="fetch the CTC training and test zips if absent")
    ap.add_argument("--yolo", action="store_true", help="also write a YOLO dataset from the labelled clips (source use)")
    ap.add_argument("--no-test", action="store_true", help="skip the unlabelled test sequences ({DS}_adapt)")
    ap.add_argument("--src-split", type=float, default=None,
                    help="also write {DS}_srctrain/{DS}_srcval (temporal hold-out of this fraction per clip) for source training")
    ap.add_argument("--tiles", type=str, default=None,
                    help="COLSxROWS, e.g. 3x2: also write spatially tiled domains {DS}_t3x2_{eval,adapt,all} (see §11)")
    args = ap.parse_args()
    root = args.root
    for ds in args.datasets:
        print(f"== {ds}")
        raw, raw_test = root / "raw" / ds, root / "raw_test" / ds
        if args.download:
            download(CTC_TRAIN_URL.format(ds=ds), root / f"{ds}_train.zip", raw)
            if not args.no_test:
                download(CTC_TEST_URL.format(ds=ds), root / f"{ds}_test.zip", raw_test)
                # the test zip extracts to raw_test/../{DS}; normalise to raw_test/{DS}
                extracted = root / ds
                if extracted.exists() and not raw_test.exists():
                    raw_test.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(extracted), str(raw_test))
        stats = {}
        labelled = []
        for seq in ("01", "02"):
            clip = f"{ds}_train{seq}"
            st_dir = raw / f"{seq}_ST"
            convert_sequence(raw / seq, root / "frames" / f"{ds}_eval" / clip, raw / f"{seq}_GT",
                             st_dir if st_dir.exists() else None,
                             root / "annotations_mot" / f"{ds}_eval" / clip / "gt.txt", stats)
            labelled.append((root / "frames" / f"{ds}_eval" / clip, root / "annotations_mot" / f"{ds}_eval" / clip / "gt.txt"))
        if not args.no_test and raw_test.exists():
            for seq in ("01", "02"):
                convert_sequence(raw_test / seq, root / "frames" / f"{ds}_adapt" / f"{ds}_test{seq}", None, None, None, stats)
        # transductive variant: all four clips under one domain (symlinks)
        all_f, all_a = root / "frames" / f"{ds}_all", root / "annotations_mot" / f"{ds}_all"
        all_f.mkdir(parents=True, exist_ok=True)
        all_a.mkdir(parents=True, exist_ok=True)
        for dom in (f"{ds}_eval", f"{ds}_adapt"):
            for clip_dir in sorted((root / "frames" / dom).glob("*")) if (root / "frames" / dom).exists() else []:
                link = all_f / clip_dir.name
                if not link.exists():
                    os.symlink(clip_dir.resolve(), link)
                gt = root / "annotations_mot" / dom / clip_dir.name / "gt.txt"
                if gt.exists():
                    (all_a / clip_dir.name).mkdir(exist_ok=True)
                    if not (all_a / clip_dir.name / "gt.txt").exists():
                        os.symlink(gt.resolve(), all_a / clip_dir.name / "gt.txt")
        # source variant: the labelled pair under {DS}_src (used for SIM+ / any CTC set as a source)
        src_f, src_a = root / "frames" / f"{ds}_src", root / "annotations_mot" / f"{ds}_src"
        src_f.mkdir(parents=True, exist_ok=True)
        src_a.mkdir(parents=True, exist_ok=True)
        for (fd, gt) in labelled:
            if not (src_f / fd.name).exists():
                os.symlink(fd.resolve(), src_f / fd.name)
            (src_a / fd.name).mkdir(exist_ok=True)
            if not (src_a / fd.name / "gt.txt").exists():
                os.symlink(gt.resolve(), src_a / fd.name / "gt.txt")
        if args.yolo:
            write_yolo(root, ds, labelled)
        if args.src_split:
            write_src_split(root, ds, labelled, args.src_split)
        if args.tiles:
            cols, rows = (int(v) for v in args.tiles.lower().split("x"))
            write_tiles(root, ds, cols, rows)
        json.dump(stats, open(root / f"stats_{ds}.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
