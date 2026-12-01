#!/usr/bin/env python3
"""Reported readings of the count-term ports next to the paper's no-count ports, from the NMS-0.25 chain outputs:
mAP50 (NMS'd raw / +re-scoring), HOTA (fixed gate raw / matched = re-scored + remap), D-ECE (raw / rs+remap),
tracks and boxes per frame above tau_h. Count arms' calibration rows come from <root>/calib_count, base arms' from
<root>/calib. Prints the table and writes results/count_loss_other_methods.csv.
    python experiments/count_loss_other_methods/report_count_chain.py
"""
import csv, json, os, sys
from pathlib import Path
REPO = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'testtime_eval'))
os.environ['NMS025_EXTRA'] = str(REPO / 'experiments/count_loss_other_methods/manifest_count.py')
import ddetr_manifest as M
ns = {'__file__': os.environ['NMS025_EXTRA']}; exec(open(os.environ['NMS025_EXTRA']).read(), ns); BASE_KEY = ns['BASE_KEY']
DOM = {'cfc22': 'kenai-channel', 'animaltrack': 'test'}
NAN = float('nan')

def ev(d, ds):
    f = Path(d) / f'results_{DOM[ds]}.json'
    if not f.exists():
        return {}
    r = json.load(open(f))
    return dict(map=r['detection']['mAP50'], hota=r['tracking_quality']['HOTA'], tracks=r['counting']['total_pred_tracks'],
                P=r['detection']['precision'], R=r['detection']['recall'])

def arm(ds, key, calib):
    root = Path(M.ROOT[ds]); d = root / key
    if not (d / 'nms' / '.done').exists():
        return None
    e = {k: ev(d / f'eval_{k}', ds) for k in ('raw', 'avg', 'raw_remap', 'avg_remap')}
    c = lambda tag, f: calib.get(f'{key}_{tag}', {}).get(f, NAN)
    return dict(map_raw=e['raw'].get('map', NAN), map_avg=e['avg'].get('map', NAN), hota_raw=e['raw'].get('hota', NAN),
                hota_matched=e['avg_remap'].get('hota', NAN), hota_remap=e['raw_remap'].get('hota', NAN),
                ece_raw=c('raw', 'ece_ge0.1'), ece_matched=c('avg_remap', 'ece_ge0.1'), gap_raw=c('raw', 'gate_gap'),
                dens_hi=c('raw', 'dens_hi'), tracks_raw=e['raw'].get('tracks', NAN), tracks_matched=e['avg_remap'].get('tracks', NAN),
                P=e['raw'].get('P', NAN), R=e['raw'].get('R', NAN))

f3 = lambda x: '  --' if x != x else f'{x:.3f}'
rows, lines = [], []
for ds in ('cfc22', 'animaltrack'):
    root = Path(M.ROOT[ds])
    cal_b = json.load(open(root / 'calib' / 'calibration_metrics.json')) if (root / 'calib' / 'calibration_metrics.json').exists() else {}
    cal_c = json.load(open(root / 'calib_count' / 'calibration_metrics.json')) if (root / 'calib_count' / 'calibration_metrics.json').exists() else {}
    lines += [f'\n### {ds}: port vs port + count term (NMS 0.25; base = paper row)',
              '| arm | mAP50 raw base -> +cnt | mAP50 +rs base -> +cnt | HOTA fixed base -> +cnt | HOTA matched base -> +cnt | D-ECE raw base -> +cnt | D-ECE rs+remap base -> +cnt | tracks raw base -> +cnt | n>=th base -> +cnt |',
              '|---|---|---|---|---|---|---|---|---|']
    for key, _, _ in M.ARMS[ds]:
        if 'count' not in key:
            continue
        c = arm(ds, key, cal_c); bk = BASE_KEY.get(key, ''); b = arm(ds, bk, cal_b) if bk else None; note = ''
        if bk and b is None:  # the paper's chain may hold only the other head (e.g. AnimalTrack titan_cal_stu)
            alt = bk[:-4] + ('_stu' if bk.endswith('_tch') else '_tch'); b = arm(ds, alt, cal_b)
            note = f' (base = {alt})' if b is not None else ' (no paper row)'
        if c is None:
            lines.append(f'| {key} | (not evaluated yet) | | | | | | | |'); continue
        g = lambda f: f'{f3(b[f]) if b else "  --"} -> {f3(c[f])}'
        ti = lambda v: '--' if v != v else f'{int(v)}'
        lines.append(f'| {key}{note} | {g("map_raw")} | {g("map_avg")} | {g("hota_raw")} | {g("hota_matched")} | {g("ece_raw")} | {g("ece_matched")} | '
                     f'{ti(b["tracks_raw"]) if b else "--"} -> {ti(c["tracks_raw"])} | {g("dens_hi")} |')
        rows.append(dict(ds=ds, arm=key, base=BASE_KEY.get(key, ''), **{f'cnt_{k}': v for k, v in c.items()}, **({f'base_{k}': v for k, v in b.items()} if b else {})))
out = REPO / 'results'
if rows:
    keys = sorted({k for r in rows for k in r})
    with open(out / 'count_loss_other_methods.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print('\n'.join(lines))
