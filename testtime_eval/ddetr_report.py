#!/usr/bin/env python
"""Assemble the NMS-0.25 readings of every Def-DETR arm (ddetr_chain.sh outputs) into one CSV + markdown per dataset.
Columns mirror the paper's: mAP50 raw / +re-scoring, D-ECE raw / remap-alone / re-scored+remap, gap and density at tau_h
(raw), HOTA fixed gate (raw) / remap alone / matched (+re-scoring +remap), tracks, P/R.
  python ddetr_report.py [ds ...]   -> <root>/report.csv, <root>/report.md and stdout
"""
import csv, json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ddetr_manifest as M

DOM = {"cfc22": "kenai-channel", "animaltrack": "test", "hela": "Fluo-N2DL-HeLa_t3x2_eval"}
NAN = float("nan")


def ev(d, ds):
    f = Path(d) / f"results_{DOM[ds]}.json"
    if not f.exists():
        return {}
    r = json.load(open(f))
    det = r["detection"]
    fp = det.get("fp", det.get("false_positives", det.get("total_fp", NAN)))
    return dict(map=det["mAP50"], hota=r["tracking_quality"]["HOTA"], P=det["precision"],
                R=det["recall"], tracks=r["counting"]["total_pred_tracks"], mae=r["counting"].get("mae", NAN), fp=fp)


def calib_txt(d):
    f = Path(d) / "_calib.txt"
    return json.load(open(f)) if f.exists() else {}


def report(ds):
    root = Path(M.ROOT[ds]); cal = {}
    cj = root / "calib" / "calibration_metrics.json"
    if cj.exists():
        cal = json.load(open(cj))
    rows = []
    for key, raw, role in M.ARMS[ds]:
        d = root / key
        if not (d / "nms" / ".done").exists():
            continue
        st = json.load(open(d / "nms" / "_nms_stats.txt")) if (d / "nms" / "_nms_stats.txt").exists() else {}
        e = {k: ev(d / f"eval_{k}", ds) for k in ("raw", "avg", "raw_remap", "avg_remap", "own")}
        own_t = float(open(d / "own_score.txt").read()) if (d / "own_score.txt").exists() else NAN
        c = {k: cal.get(f"{key}_{k}", {}) for k in ("raw", "avg", "raw_remap", "avg_remap")}
        g = lambda k, f: c[k].get(f, NAN) if c[k] else NAN
        rows.append(dict(ds=ds, arm=key, role=role,
            nms_hi_before=st.get("hi", [NAN, NAN])[0] / max(st.get("n_frames", 1), 1), nms_hi_after=st.get("hi", [NAN, NAN])[1] / max(st.get("n_frames", 1), 1),
            map_raw=e["raw"].get("map", NAN), map_avg=e["avg"].get("map", NAN),
            ece_raw=g("raw", "ece_ge0.1"), ece_raw_remap=g("raw_remap", "ece_ge0.1"), ece_avg=g("avg", "ece_ge0.1"), ece_avg_remap=g("avg_remap", "ece_ge0.1"),
            gap_raw=g("raw", "gate_gap"), gap_avg_remap=g("avg_remap", "gate_gap"), gap_raw_remap=g("raw_remap", "gate_gap"),
            dens_hi_raw=g("raw", "dens_hi"), dens_lo_raw=g("raw", "dens_lo"), dens_hi_avg=g("avg", "dens_hi"), prec_hi_raw=g("raw", "prec_at_gate"),
            ap50_cal_raw=g("raw", "ap50"), auroc_raw=g("raw", "auroc"), mce_raw=g("raw", "mce_ge0.1"), oracle_raw=g("raw", "oracle_ece_ge0.1"),
            hota_raw=e["raw"].get("hota", NAN), hota_avg=e["avg"].get("hota", NAN), hota_raw_remap=e["raw_remap"].get("hota", NAN), hota_avg_remap=e["avg_remap"].get("hota", NAN),
            tracks_raw=e["raw"].get("tracks", NAN), tracks_avg=e["avg"].get("tracks", NAN), tracks_raw_remap=e["raw_remap"].get("tracks", NAN), tracks_avg_remap=e["avg_remap"].get("tracks", NAN),
            P_raw=e["raw"].get("P", NAN), R_raw=e["raw"].get("R", NAN), P_raw_remap=e["raw_remap"].get("P", NAN), R_raw_remap=e["raw_remap"].get("R", NAN),
            P_avg_remap=e["avg_remap"].get("P", NAN), R_avg_remap=e["avg_remap"].get("R", NAN), mae_raw=e["raw"].get("mae", NAN),
            mae_raw_remap=e["raw_remap"].get("mae", NAN), fp_raw=e["raw"].get("fp", NAN),
            remap_tH=calib_txt(d / "raw_remap").get("tH", NAN), remap_tL=calib_txt(d / "raw_remap").get("tL", NAN),
            hota_own=e["own"].get("hota", NAN), own_t=own_t, P_own=e["own"].get("P", NAN), R_own=e["own"].get("R", NAN),
            avgremap_tH=calib_txt(d / "avg_remap").get("tH", NAN)))
    if not rows:
        print(ds, "nothing yet"); return
    with open(root / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    f3 = lambda x: "--" if x != x else f"{x:.3f}"
    f4 = lambda x: "--" if x != x else f"{x:.4f}"
    fi = lambda x: "--" if x != x else f"{int(x)}"
    hdr = "| arm | n>=th raw->nms | mAP raw | mAP +rs | ECE raw | ECE remap | ECE rs+remap | gap raw | dens_hi | HOTA fixed | HOTA remap | HOTA matched | tracks raw -> matched | P/R raw |"
    lines = [f"### {ds} (NMS 0.25 on the trained Def-DETR models' output; remap anchor = NMS'd source)", hdr, "|" + "---|" * 14]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['nms_hi_before']:.2f}->{r['nms_hi_after']:.2f} | {f4(r['map_raw'])} | {f4(r['map_avg'])} | {f3(r['ece_raw'])} | {f3(r['ece_raw_remap'])} | {f3(r['ece_avg_remap'])} | "
                     f"{'--' if r['gap_raw']!=r['gap_raw'] else '%+.2f'%r['gap_raw']} | {f3(r['dens_hi_raw'])[:-1] if r['dens_hi_raw']==r['dens_hi_raw'] else '--'} | {f4(r['hota_raw'])} | {f4(r['hota_raw_remap'])} | {f4(r['hota_avg_remap'])} | "
                     f"{fi(r['tracks_raw'])} -> {fi(r['tracks_avg_remap']) if r['tracks_avg_remap']==r['tracks_avg_remap'] else fi(r['tracks_raw_remap'])} | {f3(r['P_raw'])}/{f3(r['R_raw'])} |")
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for ds in (sys.argv[1:] or list(M.ARMS)):
        report(ds)
