"""Shared readers for the site builders: detection dumps, annotations and the evaluator's matching rule."""
import json, os
import numpy as np

# Site paths: the one place the builders read machine-specific locations from. Set them in the environment or edit the stubs.
# The names match paths.sh on the main branch.
DATA_ROOT = os.environ.get("DATA_ROOT", "/path/to/data")            # CFC22/, CTC/ as written by setup/download_data.sh
CFC22_ROOT = os.environ.get("CFC22_ROOT", f"{DATA_ROOT}/CFC22")
CTC_ROOT = os.environ.get("CTC_ROOT", f"{DATA_ROOT}/CTC")
RUNS_ROOT = os.environ.get("RUNS_ROOT", "/path/to/runs")            # experiment outputs (nms025_2026-10/, ...)
WORK_ROOT = os.environ.get("WORK_ROOT", "/path/to/work")            # local working copies (per-epoch dumps)
REMOTE = os.environ.get("REMOTE", "user@cluster.example.edu")       # cluster login that holds the AnimalTrack frames
REMOTE_BASE = os.environ.get("REMOTE_BASE", "/path/to/cluster/project")

EPOCHS = os.environ.get("TRACE_EPOCH_DUMPS", f"{WORK_ROOT}/cfc_denoiser_exps_local/epochs_2026-10")
FRAMES = os.environ.get("CFC22_FRAMES", f"{CFC22_ROOT}/frames/cfc++/kenai-channel")
ANN = os.environ.get("CFC22_ANN", f"{CFC22_ROOT}/annotations_mot/kenai-channel")
PAPER = os.environ.get("TRACE_PAPER", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "TrajectoryOD", "paper"))   # main-branch checkout next to this one
TAU_H, TAU_L, AUTO = 0.3, 0.1, 10


def dump_dir(arm, epoch, reading="raw"):
    sub = {"raw": "dets_kenai-channel", "avg": "dets_avg", "remap": "dets_remap", "gater": "dets_avg_remap"}[reading]
    return os.path.join(EPOCHS, arm, f"ep{epoch:03d}", sub)


def clips():
    return sorted(f[:-5] for f in os.listdir(dump_dir("source", 0)) if f.endswith(".json"))


def load_dump(arm, epoch, reading, clip):
    """{frame: (n,5) x1,y1,x2,y2,score in annotation pixels}, (W, H)."""
    j = json.load(open(os.path.join(dump_dir(arm, epoch, reading), clip + ".json")))
    W, H = j["image_size"]; out = {}
    for stem, rows in j["frames"].items():
        d = np.asarray(rows, float).reshape(-1, 5) if rows else np.zeros((0, 5))
        out[int(stem)] = np.column_stack([(d[:, 0] - d[:, 2] / 2) * W, (d[:, 1] - d[:, 3] / 2) * H,
                                          (d[:, 0] + d[:, 2] / 2) * W, (d[:, 1] + d[:, 3] / 2) * H, d[:, 4]]) if len(d) else np.zeros((0, 5))
    return out, (W, H)


def load_gt(clip):
    """{frame0: (n,4) xyxy}, first evaluated frame."""
    per = {}
    for line in open(os.path.join(ANN, clip, "gt.txt")):
        a = line.strip().split(",")
        if len(a) < 6: continue
        f = int(a[0]) - 1; x, y, w, h = map(float, a[2:6])
        per.setdefault(f, []).append([x, y, x + w, y + h])
    first = min(per) if per else 0
    return {f: np.asarray(b) for f, b in per.items()}, max(0, first - AUTO)


def iou_mat(a, b):
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match(dets, gts):
    """Greedy by score at IoU 0.5 (the evaluator's rule): tp mask over dets, matched mask over gts."""
    tp = np.zeros(len(dets), bool); used = np.zeros(len(gts), bool)
    if len(dets) and len(gts):
        M = iou_mat(dets[:, :4], gts)
        for i in np.argsort(-dets[:, 4]):
            row = M[i].copy(); row[used] = -1; j = int(np.argmax(row))
            if row[j] >= 0.5: tp[i] = True; used[j] = True
    return tp, used
