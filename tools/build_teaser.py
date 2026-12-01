#!/usr/bin/env python3
"""The opening figure: one clip per domain as a GIF, each clip three times (source, self-training, ours after GATER),
with the boxes above the tracker's high gate coloured by the evaluator's matching rule.

  static/media/teaser_<domain>.gif, teaser_<domain>.jpg (poster)
  static/data/trace-teaser.js                             per-panel counts and sizes, read by static/js/site.js

Detections are the paper's NMS-0.25 chain on the shared Deformable DETR source (TRACE_NMS025, as fig_teaser_domains.py reads
it): source and self-training on raw scores at the fixed gate, ours after GATER.  "Ours" is TRACE on CFC22 and AnimalTrack
and trajectory-only on Fluo-N2DL-HeLa.  The page does not name the detector: the figure is there for motivation.  When that folder is not there, CFC22
falls back to the YOLOv5 per-epoch dumps of tools/common.py and the other domains keep the row already in the data file.
AnimalTrack frames are fetched from the cluster into TRACE_AT_FRAMES on first use.

  python tools/build_teaser.py [domain ...]            # cfc22 hela animaltrack
  python tools/build_teaser.py --list hela             # rank candidate clips
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
from common import match, iou_mat, TAU_H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA = os.path.join(ROOT, "static", "media")
OUT = os.path.join(ROOT, "static", "data", "trace-teaser.js")
X = os.environ.get("TRACE_NMS025", f"{cm.RUNS_ROOT}/nms025_2026-10")
AT_FRAMES = os.environ.get("TRACE_AT_FRAMES", f"{cm.DATA_ROOT}/AnimalTrack_frames_cache")
HPC_AT = f"{cm.REMOTE}:{cm.REMOTE_BASE}/Data/AnimalTrack/frames/test"
READ = {"raw": "nms", "gater": "avg_remap"}
TP, FP, FN = (44, 200, 90), (240, 60, 60), (255, 215, 40)
PW, GAP = 296, 6

DOMAINS = {
    "cfc22": dict(name="CFC22", noun="fish", frames=cm.FRAMES, ann=cm.ANN, ext="jpg", auto=10, gray=0, fps=10, n=48, aspect=None,
                  arms=[("source_samebb", "raw"), ("selftrain", "raw"), ("trace", "gater")], ours="Ours",
                  clip=None, gt=(2, 6)),
    "hela": dict(name="Fluo-N2DL-HeLa", noun="nuclei", frames=f"{cm.CTC_ROOT}/frames/Fluo-N2DL-HeLa_t3x2_eval",
                 ann=f"{cm.CTC_ROOT}/annotations_mot/Fluo-N2DL-HeLa_t3x2_eval", ext="png", auto=-1, gray=None, fps=5, n=92, aspect=None,
                 arms=[("source", "raw"), ("selftrain", "raw"), ("trajonly", "gater")], ours="Ours", stretch=True,
                 clip="Fluo-N2DL-HeLa_train02_r0c0", gt=(4, 60)),   # trajectory-only leads on this dataset (the counts change as cells divide); a dense tile where it finds more nuclei than the source
    "animaltrack": dict(name="AnimalTrack", noun="animals", frames=AT_FRAMES, ann=os.path.join(os.path.dirname(X), "animaltrack_annotations_mot", "test"),
                        ext="jpg", auto=0, gray=None, fps=12, n=72, aspect=None,
                        arms=[("source", "raw"), ("selftrain", "raw"), ("trace", "gater")], ours="Ours",
                        clip="horse_2", gt=(3, 20)),   # ours finds more horses than the source with no more false boxes; --list ranks pig_1 first, whose fence hides the animals
}
# local fallback for CFC22: the YOLOv5 dumps the epoch explorer uses
YOLO_FALLBACK = dict(arms=[("source", 0, "raw"), ("selftrain", 30, "raw"), ("trace_pft", 30, "gater")], detector="YOLOv5",
                     clip="2018-08-17-JD229_Channel_Stratum2_Set1_CH_2018-08-17_141004_849_1049")


def have_chain(ds):
    return os.path.isdir(os.path.join(X, ds))


def dump_path(ds, arm, reading, clip=""):
    return os.path.join(X, ds, arm, READ[reading], clip + ".json" if clip else "")


def load_dump(path):
    j = json.load(open(path)); W, H = j["image_size"]; out = {}
    for stem, rows in j["frames"].items():
        d = np.asarray(rows, float).reshape(-1, 5) if rows else np.zeros((0, 5))
        out[int(stem)] = np.column_stack([(d[:, 0] - d[:, 2] / 2) * W, (d[:, 1] - d[:, 3] / 2) * H, (d[:, 0] + d[:, 2] / 2) * W, (d[:, 1] + d[:, 3] / 2) * H, d[:, 4]]) if len(d) else np.zeros((0, 5))
    return out, (W, H)


def load_gt(cfg, clip):
    per = {}
    for line in open(os.path.join(cfg["ann"], clip, "gt.txt")):
        a = line.strip().split(",")
        if len(a) < 6: continue
        f = int(a[0]) - 1; x, y, w, h = map(float, a[2:6])
        per.setdefault(f, []).append([x, y, x + w, y + h])
    first = min(per) if per else 0
    return {f: np.asarray(b) for f, b in per.items()}, (max(0, first - cfg["auto"]) if cfg["auto"] >= 0 else 0)


def dumps_of(ds, clip):
    cfg = DOMAINS[ds]
    if have_chain(ds):
        return [load_dump(dump_path(ds, a, r, clip)) for a, r in cfg["arms"]], "Deformable DETR"
    if ds == "cfc22":
        return [cm.load_dump(a, e, r, clip) for a, e, r in YOLO_FALLBACK["arms"]], YOLO_FALLBACK["detector"]
    raise FileNotFoundError(os.path.join(X, ds))


def counts(dumps, gts, frames):
    """Per panel, per frame: found, false, missed."""
    c = np.zeros((len(dumps), len(frames), 3))
    for k, (d, _) in enumerate(dumps):
        for i, f in enumerate(frames):
            dd = d.get(f, np.zeros((0, 5))); dd = dd[dd[:, 4] >= TAU_H]; g = gts.get(f, np.zeros((0, 4)))
            tp, used = match(dd, g); c[k, i] = [tp.sum(), (~tp).sum(), (~used).sum()]
    return c


def rank(ds, top=8):
    """Clips where self-training adds false boxes, ours removes them and misses no more than the source."""
    cfg = DOMAINS[ds]; rows = []
    a, r = cfg["arms"][2]
    for fn in sorted(os.listdir(dump_path(ds, a, r))):
        clip = fn[:-5]
        try:
            dumps, _ = dumps_of(ds, clip); gts, off = load_gt(cfg, clip)
        except FileNotFoundError:
            continue
        frames = [f for f in sorted(dumps[0][0]) if f >= off][:cfg["n"]]
        if len(frames) < 40: continue
        m = counts(dumps, gts, frames).mean(1); g = np.mean([len(gts.get(f, ())) for f in frames])
        if not (cfg["gt"][0] <= g <= cfg["gt"][1]): continue
        score = (m[1, 1] - m[2, 1]) / max(g, 1) - 2 * (m[2, 1] + m[2, 2]) / max(g, 1) + (m[2, 0] - m[0, 0]) / max(g, 1)
        rows.append((score, clip, g, m))
    rows.sort(key=lambda t: -t[0])
    return rows[:top]


def frame_path(ds, clip, f):
    cfg = DOMAINS[ds]; p = os.path.join(cfg["frames"], clip, f"{f}.{cfg['ext']}")
    if not os.path.exists(p) and ds == "animaltrack":
        os.makedirs(os.path.dirname(p), exist_ok=True)
        subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{HPC_AT}/{clip}/", os.path.dirname(p) + "/"], check=True)
    return p


def build(ds):
    cfg = DOMAINS[ds]
    clip = cfg["clip"] or (rank(ds, 1)[0][1] if have_chain(ds) else YOLO_FALLBACK["clip"])
    dumps, detector = dumps_of(ds, clip)
    gts, off = load_gt(cfg, clip); W, H = dumps[0][1]
    frames = [f for f in sorted(dumps[0][0]) if f >= off][:cfg["n"]]
    c = counts(dumps, gts, frames)
    # crop: full width; a window of the target aspect centred on the annotated objects
    x0, y0, x1, y1 = 0, 0, W, H
    if cfg["aspect"]:
        h = min(H, W / cfg["aspect"]); ys = np.concatenate([gts[f][:, [1, 3]].ravel() for f in frames if f in gts])
        cy = (np.percentile(ys, 5) + np.percentile(ys, 95)) / 2; y0 = float(np.clip(cy - h / 2, 0, H - h)); y1 = y0 + h
    ph = round(PW * (y1 - y0) / (x1 - x0)); ph -= ph % 2
    lo = hi = None
    if cfg.get("stretch"):
        s = np.concatenate([np.asarray(Image.open(frame_path(ds, clip, f)).convert("L")).ravel()[::7] for f in frames[::8]])
        lo, hi = np.percentile(s, 1), np.percentile(s, 99.9)
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(frames):
        im = Image.open(frame_path(ds, clip, f))
        if cfg["gray"] is not None:
            g = np.asarray(im.convert("RGB"))[..., cfg["gray"]]; im = Image.fromarray(np.repeat(g[..., None], 3, 2))
        elif lo is not None:
            g = np.clip((np.asarray(im.convert("L"), float) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8); im = Image.fromarray(np.repeat(g[..., None], 3, 2))
        else:
            im = im.convert("RGB")
        sx0, sy0 = im.width / W, im.height / H                       # frame pixels per annotation pixel
        base = im.crop((round(x0 * sx0), round(y0 * sy0), round(x1 * sx0), round(y1 * sy0))).resize((PW, ph), Image.LANCZOS)
        sx, sy = PW / (x1 - x0), ph / (y1 - y0)
        canvas = Image.new("RGB", (3 * PW + 2 * GAP, ph), (255, 255, 255))
        for k, (d, _) in enumerate(dumps):
            p = base.copy(); dr = ImageDraw.Draw(p)
            dd = d.get(f, np.zeros((0, 5))); dd = dd[dd[:, 4] >= TAU_H]; g = gts.get(f, np.zeros((0, 4)))
            tp, used = match(dd, g)
            for b in (g[~used] if len(g) else []):
                dr.rectangle([(b[0] - x0) * sx - 2, (b[1] - y0) * sy - 2, (b[2] - x0) * sx + 2, (b[3] - y0) * sy + 2], outline=FN, width=2)
            for b, t in zip(dd, tp):
                dr.rectangle([(b[0] - x0) * sx - 1, (b[1] - y0) * sy - 1, (b[2] - x0) * sx + 1, (b[3] - y0) * sy + 1], outline=TP if t else FP, width=2)
            canvas.paste(p, (k * (PW + GAP), 0))
        canvas.save(os.path.join(tmp, f"{i:04d}.png"))
        if i == len(frames) // 2: canvas.save(os.path.join(MEDIA, f"teaser_{ds}.jpg"), quality=82)
    # a fixed palette, so the three box colours survive: the frame in a few greys (or a colour cube), plus the boxes and white
    files = sorted(fn for fn in os.listdir(tmp) if fn.endswith(".png"))
    if cfg["gray"] is not None or cfg.get("stretch"):
        cols = [(v, v, v) for v in np.linspace(0, 255, 24).round().astype(int)]
    else:
        probe = Image.open(os.path.join(tmp, files[len(files) // 2])).quantize(60, method=Image.MEDIANCUT).getpalette()[:180]
        cols = [tuple(probe[i:i + 3]) for i in range(0, 180, 3)]
    cols += [TP, FP, FN, (255, 255, 255)]
    palimg = Image.new("P", (1, 1)); palimg.putpalette([v for col in cols for v in col] + [0] * (768 - 3 * len(cols)))
    seq = [Image.open(os.path.join(tmp, fn)).quantize(palette=palimg, dither=Image.NONE) for fn in files]
    seq[0].save(os.path.join(MEDIA, f"teaser_{ds}.gif"), save_all=True, append_images=seq[1:], duration=round(1000 / cfg["fps"]), loop=0, optimize=False, disposal=1)
    shutil.rmtree(tmp)
    m = c.mean(1)
    return dict(key=ds, name=cfg["name"], noun=cfg["noun"], detector=detector, clip=clip, frames=len(frames), fps=cfg["fps"], w=3 * PW + 2 * GAP, h=ph,
                gt_per_frame=round(float(np.mean([len(gts.get(f, ())) for f in frames])), 1),
                panels=[dict(name=n, found=round(float(a[0]), 1), false=round(float(a[1]), 1), missed=round(float(a[2]), 1))
                        for n, a in zip(["Source detector", "Self-training", cfg["ours"]], m)])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for ds in args or list(DOMAINS):
            print(ds)
            for s, clip, g, m in rank(ds):
                print(f"  {s:+.2f} {clip}  gt {g:.1f}  source {m[0].round(1)}  self-training {m[1].round(1)}  ours {m[2].round(1)}   (found, false, missed per frame)")
        sys.exit()
    old = {}
    if os.path.exists(OUT):
        old = {r["key"]: r for r in json.loads(open(OUT).read().split("=", 1)[1].rstrip().rstrip(";"))["rows"]}
    for ds in args or list(DOMAINS):
        if not have_chain(ds) and ds != "cfc22":
            print(f"{ds}: {os.path.join(X, ds)} is not there, row left as it is"); continue
        old[ds] = build(ds)
        print(ds, old[ds]["detector"], old[ds]["clip"], f"{os.path.getsize(os.path.join(MEDIA, f'teaser_{ds}.gif')) / 1e6:.1f} MB", old[ds]["panels"])
    with open(OUT, "w") as fh:
        fh.write("window.TRACE_TEASER = " + json.dumps(dict(rows=[old[k] for k in DOMAINS if k in old]), separators=(",", ":")) + ";\n")
