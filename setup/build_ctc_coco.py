#!/usr/bin/env python
"""COCO layout of the microscopy pair for the Deformable DETR code base (third_party/DDT).

Reads the frames and MOT annotations written by setup/setup_CTC.py and writes, under --out:

  Fluo-N2DH-SIM+/         images/{train,val}   annotations/{train,val}.json    (DDT dataset 'ctc_simplus', the source)
  Fluo-N2DL-HeLa_t3x2/    images/{adapt,eval}  annotations/{adapt,eval}.json   (DDT dataset 'ctc_hela', the target)

images/<split> is a symlink to the frames of that domain, and a file name is <clip>/<frame>.png.
The adaptation tiles are unlabeled, so adapt.json lists images only.

  python setup/build_ctc_coco.py                       # CTC_ROOT -> DATA_ROOT/CTC_COCO (paths.sh)
"""
import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root

LAYOUT = {  # output folder -> {split: domain}
    "Fluo-N2DH-SIM+": {"train": "Fluo-N2DH-SIM+_srctrain", "val": "Fluo-N2DH-SIM+_srcval"},
    "Fluo-N2DL-HeLa_t3x2": {"adapt": "Fluo-N2DL-HeLa_t3x2_adapt", "eval": "Fluo-N2DL-HeLa_t3x2_eval"},
}


def domain_to_coco(frames_dir: Path, ann_dir: Path):
    images, anns = [], []
    for clip in sorted(p for p in frames_dir.iterdir() if p.is_dir()):
        frames = sorted(clip.glob("*.png"), key=lambda p: int(p.stem))
        with Image.open(frames[0]) as im:
            width, height = im.size
        boxes = {}  # 1-based frame position -> [(track id, x, y, w, h)]
        gt = ann_dir / clip.name / "gt.txt"
        if gt.exists():
            for line in open(gt):
                f, tid, x, y, w, h = line.split(",")[:6]
                boxes.setdefault(int(f), []).append((int(tid), float(x), float(y), float(w), float(h)))
        for pos, frame in enumerate(frames, start=1):
            images.append({"id": len(images) + 1, "file_name": f"{clip.name}/{frame.name}", "height": height, "width": width})
            for tid, x, y, w, h in boxes.get(pos, []):
                anns.append({"id": len(anns) + 1, "image_id": len(images), "category_id": 1, "bbox": [x or 0, y or 0, w, h],
                             "area": w * h, "iscrowd": 0, "track_id": tid - 1})
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "object"}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(paths.CTC_ROOT), help="output root of setup/setup_CTC.py")
    ap.add_argument("--out", type=Path, default=Path(paths.DATA_ROOT) / "CTC_COCO")
    a = ap.parse_args()
    for name, splits in LAYOUT.items():
        (a.out / name / "images").mkdir(parents=True, exist_ok=True)
        (a.out / name / "annotations").mkdir(parents=True, exist_ok=True)
        for split, domain in splits.items():
            frames = a.root / "frames" / domain
            if not frames.is_dir():
                print(f"[skip] {frames} not found"); continue
            coco = domain_to_coco(frames, a.root / "annotations_mot" / domain)
            json.dump(coco, open(a.out / name / "annotations" / f"{split}.json", "w"))
            link = a.out / name / "images" / split
            if not link.exists():
                os.symlink(frames.resolve(), link)
            print(f"{name}/{split}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")


if __name__ == "__main__":
    main()
