#!/usr/bin/env python3
"""static/data/trace-data.js: the numbers behind every interactive figure, read from the paper's sources so the page and
the paper cannot drift apart silently.

  results      tab:results, parsed from paper/sec/5_results.tex
  epochs       fig:epochs, paper/figures/code/data/epochs_counts.json
  reliability  fig:reliability and fig:reliability_all, paper/figures/code/data/reliability_all.json
  others       fig:ports and the count-loss variants, paper/figures/code/fig_ports.py and fig_ports_count_data.py
  domains      fig:teaser, parsed from paper/fig/fig_teaser_domains_tikz.tex
  calibrators  tab:suppl-calibrators-perarm, parsed from paper/tables/suppl_calibrators_perarm.tex
  density      boxes per frame above each threshold on CFC22 with YOLOv5, counted from the detection dumps
               (needs the dumps; pass --keep-density to reuse the curves already in the file)

  python tools/build_data.py [--keep-density]
"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "static", "data", "trace-data.js")
name = lambda s: re.sub(r"\\NAME\{\}", "TRACE", s).strip()


def results():
    tex = open(os.path.join(PAPER, "sec", "5_results.tex")).read()
    body = tex[tex.index(r"\begin{table*}"):tex.index(r"\end{table*}")]
    sets, cur = [], None
    for line in body.splitlines():
        if line.count("&") != 8 or "Experiment" in line or "multicolumn" in line: continue
        c = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", x).strip() for x in line.split(r"\\")[0].split("&")]
        best = [bool(re.search(r"\\textbf", x)) for x in line.split(r"\\")[0].split("&")][2:]
        if "," in c[0] and "GT" not in c[0]:
            ds, det = [x.strip() for x in c[0].split(",")]
            cur = dict(dataset=ds, detector=det, gt=None, rows=[]); sets.append(cur)
        m = re.search(r"GT \$([\d.]+)\$", c[0])
        if m: cur["gt"] = float(m.group(1))
        v = [None if x == "--" else float(x) for x in c[2:]]
        cur["rows"].append(dict(name=name(c[1]), map_raw=v[0], map_gater=v[1], ece_raw=v[2], ece_remap=v[3], boxes=v[4],
                                hota_fixed=v[5], hota_matched=v[6], best=[k for k, b in zip(("map_raw", "map_gater", "ece_raw", "ece_remap", "boxes", "hota_fixed", "hota_matched"), best) if b]))
    assert len(sets) == 6 and sum(len(s["rows"]) for s in sets) == 28, [(s["dataset"], len(s["rows"])) for s in sets]
    return sets


def epochs():
    d = json.load(open(os.path.join(PAPER, "figures", "code", "data", "epochs_counts.json")))
    out = dict(gt_per_frame=round(d["gt_per_frame"], 3), arms={})
    for arm, rows in d["counts"].items():
        out["arms"][arm] = [dict(epoch=int(e), on=round(r["on"], 3), off=round(r["off"], 3),
                                 conf_on=round(r["on_srcbox_mean"], 4), conf_off=round(r["off_srcbox_mean"], 4),
                                 map=round(r["metrics"]["mAP50"], 4), hota=round(r["metrics"]["hota_fixed"], 4),
                                 hota_gater=round(r["metrics"]["hota_gater"], 4))
                            for e, r in sorted(rows.items(), key=lambda kv: int(kv[0]))]
    return out


def reliability():
    d = json.load(open(os.path.join(PAPER, "figures", "code", "data", "reliability_all.json")))
    out = []
    for x in d:
        ds, det = x["label"].split("\n")
        u = "traceu" in x["panels"][2]["file"]
        names = ["Source", "Self-training", "TRACE-U" if u else "TRACE", ("TRACE-U" if u else "TRACE") + " + GATER"]
        out.append(dict(dataset=ds, detector=det, gate=x["gate"], panels=[
            dict(name=n, ece=round(p["ece"], 3), gap=round(p["gap"], 3),
                 bins=[[round(b["c"], 4), round(b["a"], 4), b["n"]] for b in p["bins"] if b["n"]])
            for n, p in zip(names, x["panels"])]))
    return out


def others():
    sys.path.insert(0, os.path.join(PAPER, "figures", "code"))
    import matplotlib; matplotlib.use("Agg")
    from fig_ports import DATASETS
    from fig_ports_count_data import COUNT
    try:  # Fluo-N2DL-HeLa: the count is the source detector's own trajectory count, not an annotation
        from fig_ports_count_data import COUNT_LABELFREE
    except ImportError:
        COUNT_LABELFREE = {}
    keys = ("map_raw", "map_gater", "ece_raw", "ece_gater", "hota_fixed", "hota_matched")
    out = []
    for ds, rows, _native in DATASETS:
        ms = []
        for r in rows:
            m = dict(name=r[0], kind=r[1], **dict(zip(keys, r[2:])))
            c = COUNT.get(ds, {}).get(r[0]) or COUNT_LABELFREE.get(ds, {}).get(r[0])
            if c: m["count"] = dict(zip(keys, c))
            ms.append(m)
        o = dict(dataset=ds, methods=ms, has_count=ds in COUNT or ds in COUNT_LABELFREE)
        if ds in COUNT_LABELFREE: o["count_note"] = "count estimated by the source detector, no annotation"
        out.append(o)
    return out


def domains():
    tex = open(os.path.join(PAPER, "fig", "fig_teaser_domains_tikz.tex")).read()
    rows, cur, panel = [], None, None
    col = {"white": "gt", "TzTP": "tp", "TzFP": "fp", "TzFN": "fn"}
    for line in tex.splitlines():
        m = re.match(r"% ---- (\w+)", line)
        if m: cur = dict(key=m.group(1), panels=[]); rows.append(cur); continue
        m = re.search(r"at \(([\d.]+),([\d.]+)\) \{\\includegraphics\[width=([\d.]+)in,height=([\d.]+)in\]", line)
        if m:
            x, y, w, h = map(float, m.groups()); panel = dict(x=x, y=y, w=w, h=h, boxes=[]); cur["panels"].append(panel); continue
        m = re.match(r"\\draw\[(white|TzTP|TzFP|TzFN),[^\]]*\] \(([-\d.]+),([-\d.]+)\) rectangle \(([-\d.]+),([-\d.]+)\)", line)
        if m and panel:
            x0, y0, x1, y1 = map(float, m.groups()[1:])
            bx = [(min(x0, x1) - panel["x"]) / panel["w"], 1 - (max(y0, y1) - panel["y"]) / panel["h"], abs(x1 - x0) / panel["w"], abs(y1 - y0) / panel["h"]]
            if bx[0] < 1 and bx[1] < 1 and bx[0] + bx[2] > 0 and bx[1] + bx[3] > 0:
                panel["boxes"].append([col[m.group(1)]] + [round(v, 4) for v in bx])
            continue
        m = re.match(r"\\node\[ttl\] at \([^)]*\) \{(.*)\};", line)
        if m and panel: panel["title"] = m.group(1); continue
        m = re.match(r"\\node\[cnt\] at \([^)]*\) \{(.*)\};", line)
        if m and panel: panel["count"] = m.group(1)
    titles = [p.get("title") for p in rows[0]["panels"]]
    for r in rows:
        r["aspect"] = round(r["panels"][0]["w"] / r["panels"][0]["h"], 4)
        for p, t in zip(r["panels"], titles):
            p["title"] = t; [p.pop(k) for k in "xywh"]
    return rows


def calibrators():
    """tab:suppl-calibrators-perarm: D-ECE of each experiment under six calibrators (shared Deformable DETR source)."""
    tex = open(os.path.join(PAPER, "tables", "suppl_calibrators_perarm.tex")).read()
    keys = ("raw", "ts", "platt", "isotonic", "ts_rho", "qmap", "ours")
    out, cur = [], None
    for line in tex.splitlines():
        m = re.search(r"\\emph\{(.+?) \(Def-DETR\)\}", line)
        if m: cur = dict(dataset=m.group(1), rows=[]); out.append(cur); continue
        if cur is None or line.count("&") != 7: continue
        c = [re.sub(r"\\(textbf|emph)\{([^{}]*)\}", r"\2", x) for x in line.split(r"\\")[0].split("&")]
        c = [re.sub(r"\\(textbf|emph)\{([^{}]*)\}", r"\2", x).strip() for x in c]
        v = [float(re.match(r"([\d.]+)", x).group(1)) for x in c[1:]]
        cur["rows"].append(dict(name="Mean of the adapted experiments" if c[0] == "mean" else name(c[0]), **dict(zip(keys, v))))
    assert len(out) == 3 and all(r["rows"][-1]["name"].startswith("Mean") for r in out), out
    order = ["CFC22", "Fluo-N2DL-HeLa", "AnimalTrack"]
    return sorted(out, key=lambda r: order.index(r["dataset"]))


def density():
    taus = np.round(np.arange(0.02, 1.0, 0.02), 2)
    arms = {"source": ("source", 0, "raw"), "selftrain": ("selftrain", 30, "raw"), "selftrain_gater": ("selftrain", 30, "gater"),
            "trace": ("trace_pft", 30, "raw"), "trace_gater": ("trace_pft", 30, "gater")}
    out = dict(taus=taus.tolist(), tau_h=TAU_H, tau_l=TAU_L, curves={})
    nf = ngt = 0
    acc = {k: [np.zeros(len(taus)), np.zeros(len(taus))] for k in arms}
    for c in clips():
        gts, off = load_gt(c)
        dumps = {k: load_dump(*a, c)[0] for k, a in arms.items()}
        for f in sorted(dumps["source"]):
            if f < off: continue
            g = gts.get(f, np.zeros((0, 4))); nf += 1; ngt += len(g)
            for k, d in dumps.items():
                dd = d.get(f, np.zeros((0, 5))); dd = dd[dd[:, 4] >= taus[0]]
                if not len(dd): continue
                tp, _ = match(dd, g)        # matched over every box above the lowest threshold, as the evaluator does
                acc[k][0] += (dd[:, 4][None, :] >= taus[:, None]).sum(1)
                acc[k][1] += ((dd[:, 4][None, :] >= taus[:, None]) & tp[None, :]).sum(1)
    for k, (n, t) in acc.items():
        out["curves"][k] = dict(n=(n / nf).round(3).tolist(), real=(t / nf).round(3).tolist())
    out["gt_per_frame"] = round(ngt / nf, 3); out["frames"] = nf
    return out


if __name__ == "__main__":
    data = dict(results=results(), epochs=epochs(), reliability=reliability(), others=others(), domains=domains(), calibrators=calibrators())
    if "--keep-density" in sys.argv:
        data["density"] = json.loads(open(OUT).read().split("=", 1)[1].rstrip().rstrip(";"))["density"]
    else:
        data["density"] = density()
    with open(OUT, "w") as fh:
        fh.write("window.TRACE_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    d = data["density"]; i = d["taus"].index(0.3)
    print("boxes per frame at 0.3:", {k: (v["n"][i], v["real"][i]) for k, v in d["curves"].items()}, "gt", d["gt_per_frame"])
    print("domains:", [(r["key"], r["aspect"], [(p["title"], p["count"], len(p["boxes"])) for p in r["panels"]]) for r in data["domains"]])
    print("results:", [(s["dataset"], s["detector"], s["gt"], len(s["rows"])) for s in data["results"]])
    print("calibrators:", [(c["dataset"], len(c["rows"]), c["rows"][-1]) for c in data["calibrators"]])
    print(os.path.getsize(OUT), "bytes")
