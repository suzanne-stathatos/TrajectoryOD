#!/usr/bin/env python3
"""Media for the page, from the CFC22 YOLOv5 per-epoch dumps (paths in tools/common.py, overridable by environment).

  static/media/epoch_frame.jpg          one frame of a kenai-channel clip, for the epoch explorer
  static/data/trace-media.js            the boxes of that frame at every dumped epoch
  static/media/method.png               the method diagram of the paper
  static/media/domain_*.jpg             the three frames of the paper's first figure

  python tools/build_media.py
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA = os.path.join(ROOT, "static", "media")
CLIP = "2018-08-17-JD229_Channel_Stratum2_Set1_CH_2018-08-17_141004_849_1049"
EPOCH_LIST = list(range(0, 31, 3))
TP, FP, FN = (44, 200, 90), (240, 60, 60), (255, 215, 40)


def frame_img(f):
    im = Image.open(os.path.join(FRAMES, CLIP, f"{f}.jpg")).convert("RGB")
    g = np.asarray(im)[..., 0]                      # channel 0 of the stacked frame is the sonar image
    return Image.fromarray(np.repeat(g[..., None], 3, 2))


def boxes_at(d, g, f):
    dd = d.get(f, np.zeros((0, 5))); dd = dd[dd[:, 4] >= TAU_H]
    gg = g.get(f, np.zeros((0, 4)))
    tp, used = match(dd, gg)
    return dd, tp, gg[~used] if len(gg) else gg


def epoch_frame():
    """The frame where self-training's flood is largest at the last epoch, with every epoch's boxes at the fixed gate."""
    gts, off = load_gt(CLIP)
    last, (W, H) = load_dump("selftrain", 30, "raw", CLIP)
    cand = [f for f in sorted(last) if f >= off and 3 <= len(gts.get(f, ())) <= 5]
    f = max(cand, key=lambda f: int((last[f][:, 4] >= TAU_H).sum()))
    im = frame_img(f); im.save(os.path.join(MEDIA, "epoch_frame.jpg"), quality=86)
    out = dict(frame=f, w=im.width, h=im.height, gt=(gts[f] / [W, H, W, H]).round(4).tolist(), arms={})
    for arm in ("selftrain", "trace_pft"):
        out["arms"][arm] = {}
        for e in EPOCH_LIST:
            d, _ = load_dump("source" if e == 0 else arm, e, "raw", CLIP)
            dd, tp, miss = boxes_at(d, gts, f)
            out["arms"][arm][e] = dict(boxes=[[*(b[:4] / [W, H, W, H]).round(4).tolist(), round(float(b[4]), 3), int(t)] for b, t in zip(dd, tp)],
                                       missed=(miss / [W, H, W, H]).round(4).tolist() if len(miss) else [])
    return out


def paper_assets():
    tmp = tempfile.mkdtemp()
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", os.path.join(PAPER, "fig", "TRACE_detailed_bigger_text.pdf"), os.path.join(tmp, "m")], check=True)
    im = Image.open(os.path.join(tmp, "m.png")).convert("RGB")
    ink = np.where(np.asarray(im).min(2) < 245)                      # the PDF page is larger than the drawing
    im.crop((ink[1].min() - 6, ink[0].min() - 6, ink[1].max() + 7, ink[0].max() + 7)).save(os.path.join(MEDIA, "method.png"), optimize=True)
    shutil.rmtree(tmp)
    for ds in ("cfc22", "hela", "animaltrack"):
        Image.open(os.path.join(PAPER, "figures", "teaser_tiles", ds + ".png")).convert("RGB").save(os.path.join(MEDIA, f"domain_{ds}.jpg"), quality=88)


if __name__ == "__main__":
    os.makedirs(MEDIA, exist_ok=True)
    media = dict(epoch=epoch_frame())
    paper_assets()
    with open(os.path.join(ROOT, "static", "data", "trace-media.js"), "w") as fh:
        fh.write("window.TRACE_MEDIA = " + json.dumps(media, separators=(",", ":")) + ";\n")
    print("epoch frame", media["epoch"]["frame"], {a: {e: len(v["boxes"]) for e, v in d.items()} for a, d in media["epoch"]["arms"].items()})
