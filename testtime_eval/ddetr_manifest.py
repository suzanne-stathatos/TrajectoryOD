#!/usr/bin/env python
"""Manifest of every Deformable-DETR dump the paper reads, for the "NMS 0.25, as trained" pass
(nms_dump.py + ddetr_chain.sh). role: full = raw/re-scored/remap/both readings + evals (reported rows);
raw = raw reading only (the other head of a port, or a collapsed arm).  Prints "ds key raw_dir role".
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import sys
X = paths.RUNS_ROOT
C = f"{X}/calibration"
SF = f"{paths.WORK_ROOT}/sfda_detections"
CTC = paths.CTC_ROOT
HDOM = "Fluo-N2DL-HeLa_t3x2_eval"
HL = f"{CTC}/exps/hpc/microscopy_hela_t3x2"
HP = f"{CTC}/exps/hpc/ddetr_samebb_ctc_hela"

ARMS = {
 "cfc22": [
  ("source",        f"{X}/unsup_trace_u/ddetr/dets_src_kenai-channel_full", "full"),   # tab:results source (control dump)
  ("source_samebb", f"{SF}/ddetr_source_cfc22_source", "full"),                                 # tab:samebb source + remap reference
  ("selftrain",     f"{C}/ddetr_ctrl_dumps/selftrain/dets_kenai-channel", "full"),
  ("trajonly",      f"{C}/ddetr_ctrl_dumps/trajonly/dets_kenai-channel", "full"),
  ("traceu",        f"{C}/ddetr_ctrl_dumps/srcmodel/dets_kenai-channel", "full"),
  ("trace",         f"{SF}/ddetr_trace_frozen_cfc22_adapted", "full"),                          # == offline_eval cfc22_ddetr_adapted
  ("trace_ema",     f"{SF}/ddetr_trace_ema_cfc22_adapted", "full"),
  ("mic_stu",       f"{SF}/ddetr_mic_cfc22_adapted_stu", "full"),      ("mic_tch",       f"{SF}/ddetr_mic_cfc22_adapted_tch", "raw"),
  ("mic_cal_stu",   f"{SF}/ddetr_mic_cal_cfc22_adapted_stu", "full"),  ("mic_cal_tch",   f"{SF}/ddetr_mic_cal_cfc22_adapted_tch", "raw"),
  ("titan_tch",     f"{SF}/ddetr_titan_cfc22_adapted_tch", "full"),    ("titan_stu",     f"{SF}/ddetr_titan_cfc22_adapted_stu", "raw"),
  ("titan_cal_tch", f"{SF}/ddetr_titan_cal_cfc22_adapted_tch", "full"),("titan_cal_stu", f"{SF}/ddetr_titan_cal_cfc22_adapted_stu", "raw"),
  ("ddt_tch",       f"{SF}/ddetr_ddt_cfc22_adapted_tch", "full"),      ("ddt_stu",       f"{SF}/ddetr_ddt_cfc22_adapted_stu", "raw"),
  ("ddt_cal_tch",   f"{SF}/ddetr_ddt_cal_cfc22_adapted_tch", "full"),  ("ddt_cal_stu",   f"{SF}/ddetr_ddt_cal_cfc22_adapted_stu", "raw"),
  ("wsco_cal_tch",  f"{SF}/ddetr_wsco_cal_cfc22_adapted_tch", "full"), ("wsco_cal_stu",  f"{SF}/ddetr_wsco_cal_cfc22_adapted_stu", "raw"),
  ("at_sf_cal_tch", f"{SF}/ddetr_at_sf_cal_cfc22_adapted_tch", "full"),("at_sf_cal_stu", f"{SF}/ddetr_at_sf_cal_cfc22_adapted_stu", "raw"),
  ("at_cal_stu",    f"{SF}/ddetr_at_cal_cfc22_adapted_stu", "raw"),    ("at_cal_tch",    f"{SF}/ddetr_at_cal_cfc22_adapted_tch", "raw"),
  ("cgsa_stu",      f"{SF}/ddetr_cgsa_cfc22_adapted_stu", "raw"),      ("cgsa_tch",      f"{SF}/ddetr_cgsa_cfc22_adapted_tch", "raw"),
  ("cgsa_cal_stu",  f"{SF}/ddetr_cgsa_cal_cfc22_adapted_stu", "raw"),  ("cgsa_cal_tch",  f"{SF}/ddetr_cgsa_cal_cfc22_adapted_tch", "raw"),
  ("cgsa_emafix_cal_stu", f"{SF}/ddetr_cgsa_emafix_cal_cfc22_adapted_stu", "raw"), ("cgsa_emafix_cal_tch", f"{SF}/ddetr_cgsa_emafix_cal_cfc22_adapted_tch", "raw"),
  ("cleanadapt",    f"{SF}/ddetr_cleanadapt_cfc22_adapted", "raw"),
 ],
 "animaltrack": [
  ("source",    f"{C}/at_ddetr_dumps/source/dets_test", "full"),
  ("selftrain", f"{C}/at_ddetr_dumps/selftrain/dets_test", "full"),
  ("trajonly",  f"{C}/at_ddetr_dumps/trajonly/dets_test", "full"),
  ("trace",     f"{C}/at_ddetr_dumps/trace/dets_test", "full"),
  ("traceu",    f"{C}/at_ddetr_dumps/traceu/dets_test", "full"),
  ("mic_stu",   f"{C}/ports_animaltrack/mic_stu/dets_test", "full"),       ("mic_tch",   f"{C}/ports_animaltrack/mic_tch/dets_test", "raw"),
  ("mic_cal_stu", f"{C}/ports_animaltrack/mic_cal_stu/dets_test", "full"), ("mic_cal_tch", f"{C}/ports_animaltrack/mic_cal_tch/dets_test", "raw"),
  ("titan_tch", f"{C}/ports_animaltrack/titan_tch/dets_test", "full"),     ("titan_stu", f"{C}/ports_animaltrack/titan_stu/dets_test", "raw"),
  ("titan_cal_stu", f"{C}/ports_animaltrack/titan_cal_stu/dets_test", "full"),   # no titan_cal_tch dump exists
  ("ddt_tch",   f"{C}/ports_animaltrack/ddt_tch/dets_test", "full"),       ("ddt_stu",   f"{C}/ports_animaltrack/ddt_stu/dets_test", "raw"),
  ("ddt_cal_tch", f"{C}/ports_animaltrack/ddt_cal_tch/dets_test", "full"), ("ddt_cal_stu", f"{C}/ports_animaltrack/ddt_cal_stu/dets_test", "raw"),
  ("wsco_tch",  f"{C}/ports_animaltrack/wsco_tch/dets_test", "full"),      ("wsco_stu",  f"{C}/ports_animaltrack/wsco_stu/dets_test", "raw"),
  ("at_sf_tch", f"{C}/ports_animaltrack/at_sf_tch/dets_test", "full"),     ("at_sf_stu", f"{C}/ports_animaltrack/at_sf_stu/dets_test", "raw"),
  ("at_sf_cal_tch", f"{C}/ports_animaltrack/at_sf_cal_tch/dets_test", "full"), ("at_sf_cal_stu", f"{C}/ports_animaltrack/at_sf_cal_stu/dets_test", "raw"),
  ("cgsa_tch",  f"{C}/ports_animaltrack/cgsa_tch/dets_test", "full"),      ("cgsa_stu",  f"{C}/ports_animaltrack/cgsa_stu/dets_test", "raw"),
  ("wsco_cal_tch", f"{C}/ports_animaltrack/wsco_cal_tch/dets_test", "full"), ("wsco_cal_stu", f"{C}/ports_animaltrack/wsco_cal_stu/dets_test", "raw"),
  ("cgsa_cal_tch", f"{C}/ports_animaltrack/cgsa_cal_tch/dets_test", "full"), ("cgsa_cal_stu", f"{C}/ports_animaltrack/cgsa_cal_stu/dets_test", "raw"),
 ],
 "hela": [
  ("source",    f"{CTC}/preflight/dump_ddetr_{HDOM}/dets", "full"),
  ("selftrain", f"{HL}/ctc_hela_ddetr_frozen_selftrain/adapt/inference_epoch30/dets", "full"),
  ("trajonly",  f"{HL}/ctc_hela_ddetr_frozen_trajonly/adapt/inference_epoch30/dets", "full"),
  ("traceu",    f"{HL}/ctc_hela_ddetr_frozen_srcmodel/adapt/inference_epoch30/dets", "full"),
  ("mic_stu",   f"{HP}/mic/eval_stu/dets_{HDOM}", "full"),         ("mic_cal_stu",   f"{HP}/mic_cal/eval_stu/dets_{HDOM}", "full"),
  ("titan_tch", f"{HP}/titan/eval_tch/dets_{HDOM}", "full"),       ("titan_cal_tch", f"{HP}/titan_cal/eval_tch/dets_{HDOM}", "full"),
  ("ddt_tch",   f"{HP}/ddt/eval_tch/dets_{HDOM}", "full"),         ("ddt_cal_tch",   f"{HP}/ddt_cal/eval_tch/dets_{HDOM}", "full"),
  ("wsco_cal_tch", f"{HP}/wsco_cal/eval_tch/dets_{HDOM}", "full"), ("at_sf_cal_tch", f"{HP}/at_sf_cal/eval_tch/dets_{HDOM}", "full"),
  ("wsco_tch",  f"{HP}/wsco/eval_tch/dets_{HDOM}", "raw"),         ("at_sf_tch",     f"{HP}/at_sf/eval_tch/dets_{HDOM}", "raw"),
  ("at_tch",    f"{HP}/at/eval_tch/dets_{HDOM}", "raw"),           ("at_cal_tch",    f"{HP}/at_cal/eval_tch/dets_{HDOM}", "raw"),
  ("cgsa_tch",  f"{HP}/cgsa/eval_tch/dets_{HDOM}", "raw"),         ("cgsa_cal_tch",  f"{HP}/cgsa_cal/eval_tch/dets_{HDOM}", "raw"),
 ],
}
# where the processed dumps go
ROOT = {"cfc22": f"{X}/nms025/cfc22", "animaltrack": f"{X}/nms025/animaltrack",
        "hela": f"{X}/nms025/hela"}
REFERENCE = {"cfc22": "source_samebb", "animaltrack": "source", "hela": "source"}   # remap anchor (NMS'd)

# NMS025_EXTRA=<python file defining ARMS> appends further arms (same ROOT / REFERENCE), e.g. the count-term ports of
# experiments/count_loss_other_methods/manifest_count.py. Unset -> the paper's manifest exactly as before.
import os as _os
if _os.environ.get("NMS025_EXTRA"):
    _ns = {"__file__": _os.environ["NMS025_EXTRA"]}
    exec(open(_os.environ["NMS025_EXTRA"]).read(), _ns)
    for _ds, _rows in _ns["ARMS"].items():
        ARMS.setdefault(_ds, []).extend(_rows)

if __name__ == "__main__":
    want = sys.argv[1:] or list(ARMS)
    for ds in want:
        for key, d, role in ARMS[ds]:
            if ds == "animaltrack":
                role = "full"   # both heads get the raw, re-scored and remap readings
            print(ds, key, d, role, ROOT[ds])
