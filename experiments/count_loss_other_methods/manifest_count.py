"""Extra ddetr_manifest entries for the count-term ports. Loaded by ddetr_manifest.py when
NMS025_EXTRA points at this file, so ddetr_nms.sh / ddetr_chain.sh read the count arms with the paper's
exact NMS-0.25 chain. Keys: <mode>[_cal]_count_<head> (canonical head only) and cleanadapt_count.
DUMPS lists what dump_count_ports_local.sh must produce: (ds, key, checkpoint, dets_dir, head, extra flags)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import paths  # site paths, set in paths.sh at the repository root
import os
X = paths.RUNS_ROOT
# COUNT_PORTS_CKPTS and COUNT_PORTS_DUMPS relocate the checkpoints and the dump folders. Unset -> under RUNS_ROOT.
CP = os.environ.get("COUNT_PORTS_CKPTS", f"{X}/count_ports")
DP = os.environ.get("COUNT_PORTS_DUMPS", f"{X}/count_ports")
SF = f"{paths.WORK_ROOT}/sfda_detections"
DINO = os.environ.get("COUNT_PORTS_DINO", f"{X}/cgsa_assets/dino_vitbase16_pretrain.pth")
CANON = {"cgsa": "stu", "cgsa_emafix": "stu", "mic": "stu", "wsco": "tch", "at": "tch", "at_sf": "tch", "ddt": "tch", "titan": "tch"}
ARMS_SPEC = {
    "cfc22": [("cgsa", "cal"), ("cgsa_emafix", "cal"), ("wsco", "cal"), ("mic", "cal"), ("at", "cal"), ("at_sf", "cal"),
              ("ddt", "cal"), ("titan", "cal"), ("mic", "native"), ("ddt", "native"), ("titan", "native")],
    "animaltrack": [("cgsa", "cal"), ("wsco", "cal"), ("mic", "cal"), ("at", "cal"), ("at_sf", "cal"), ("ddt", "cal"),
                    ("titan", "cal"), ("mic", "native"), ("ddt", "native"), ("titan", "native")],
}
ARMS, DUMPS = {"cfc22": [], "animaltrack": []}, []
for ds, spec in ARMS_SPEC.items():
    for mode, recipe in spec:
        arm = f"{mode}{'_cal' if recipe == 'cal' else ''}_count"
        head = CANON[mode]
        key = f"{arm}_{head}"
        ck = f"{CP}/{ds}/{arm}/model_last_{head}.pth"
        extra = f"--ddetr-hsa-ckpt {CP}/{ds}/{arm}/dinosaur_last.pth --ddetr-dino-weights {DINO}" if mode.startswith("cgsa") else ""
        dets = f"{SF}/ddetr_{arm}_cfc22_adapted_{head}" if ds == "cfc22" else f"{DP}/{ds}/{arm}/eval_{head}/dets_test"
        ARMS[ds].append((key, dets, "full"))
        DUMPS.append((ds, key, ck, dets, head, extra))
# CleanAdapt + count (TRACE's trainer), fixed epoch 20
ARMS["cfc22"].append(("cleanadapt_count", f"{SF}/ddetr_cleanadapt_count_cfc22_adapted", "full"))
DUMPS.append(("cfc22", "cleanadapt_count", f"{CP}/cfc22/cleanadapt_count/kenai-channel/checkpoint_epoch_020.pt",
              f"{SF}/ddetr_cleanadapt_count_cfc22_adapted", "stu", ""))
# the no-count arm each count arm is read against (base keys of ddetr_manifest.py)
BASE_KEY = {}
for ds, spec in ARMS_SPEC.items():
    for mode, recipe in spec:
        arm = f"{mode}{'_cal' if recipe == 'cal' else ''}"
        BASE_KEY[f"{arm}_count_{CANON[mode]}"] = f"{arm}_{CANON[mode]}"
BASE_KEY["cleanadapt_count"] = "cleanadapt"

if __name__ == "__main__":
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "arms"
    if what == "dumps":
        for ds, key, ck, dets, head, extra in DUMPS:
            print(ds, key, ck, dets, head, extra or "-")
    else:
        for ds in ARMS:
            for key, d, role in ARMS[ds]:
                print(ds, key, d, role)
