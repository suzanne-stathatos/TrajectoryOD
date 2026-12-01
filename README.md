# Calibration-Preserving Source-Free Detector Adaptation for Detection and Tracking in Low-SNR Video

Code for TRACE and GATER. TRACE adapts an object detector to unlabeled low-SNR video without source data. It trains on
pseudo-labels selected by trajectory, with a per-window object count as extra supervision. GATER is
the test-time step: tubelet re-scoring, then a label-free density remap.

**[Project page](https://suzanne-stathatos.github.io/TrajectoryOD/)** · **[Paper](https://arxiv.org/abs/TODO)** (arXiv link to come)

<!-- TODO(release): replace https://arxiv.org/abs/TODO with the arXiv link, here and in the Citation section -->

This README shows how to reproduce the paper's results: two detectors (YOLOv5s, Deformable DETR) on
three datasets (CFC22, Fluo-N2DL-HeLa, AnimalTrack). Run every command from the repository root.

## 1. Setup

**Install.** Use one Python environment per detector.

```bash
pip install -r environment/requirements-yolo.txt     # YOLOv5 runs and all evaluation (Python 3.12)
pip install -r environment/requirements-ddetr.txt    # Deformable DETR runs (Python 3.9)
bash third_party/setup_third_party.sh                # in the Deformable DETR environment: clones and patches DDT and TrackEval
```

**Set your paths.** Every machine-specific location is a variable in [`paths.sh`](paths.sh). Edit
the stubs there, or put your values in `paths.local.sh` (git-ignored).

| Variable | Holds |
|---|---|
| `DATA_ROOT` | Datasets. Default `./data`. |
| `YOLO_ENV`, `DDETR_ENV` | The two Python environments, one per detector. |
| `RUNS_ROOT`, `ARCHIVE_ROOT`, `WORK_ROOT` | Where runs, checkpoints and working copies live. |
| `REMOTE`, `REMOTE_BASE`, `HPC_*` | SLURM cluster login and folders. Only the scripts in `experiments/slurm/` read them. |

**Get the data.**

```bash
pip install gdown                    # AnimalTrack is hosted on Google Drive
bash setup/download_data.sh          # all three, or name one: cfc22 | ctc | animaltrack
```

| Dataset | Source | Size |
|---|---|---|
| CFC22 | [Caltech Fish Counting](https://doi.org/10.22002/D1.20198) | 131 GB |
| Fluo-N2DH-SIM+ (source), Fluo-N2DL-HeLa (target) | [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/) | under 1 GB |
| AnimalTrack | [AnimalTrack](https://hengfan2010.github.io/projects/AnimalTrack/) | Google Drive |

Each dataset has its own terms of use.

**Train the source detectors.** Checkpoints are not in the repository. The training configuration of
each one is in [`configs/source_detectors/`](configs/source_detectors/), one file per detector and dataset.

| | CFC22 | AnimalTrack | Fluo-N2DH-SIM+ |
|---|---|---|---|
| YOLOv5s | `yolov5_cfc22.yaml` | `yolov5_animaltrack.yaml` | `yolov5_fluo_simplus.yaml` |
| Deformable DETR | `ddetr_cfc22.yaml` | `ddetr_animaltrack.yaml` | `ddetr_fluo_simplus.yaml` |

```bash
yolo cfg=configs/source_detectors/yolov5_cfc22.yaml         # YOLOv5s: the file is the full Ultralytics configuration (experiments/train_source_yolo.py is the original wrapper)
bash experiments/train_source_ddetr.sh cfc22                # Deformable DETR: cfc22 | animaltrack | fluo_simplus
```

`setup/download_data.sh` also writes the YOLO and COCO layouts that these configurations read.
`experiments/slurm/sbatch_source_ddetr_fluo.sbatch` is the SLURM form of the Fluo-N2DH-SIM+ Deformable DETR run.

The source detector is the checkpoint with the best score on the source validation split, which both trainers
save as `best.pt` (YOLOv5) and `model_best.pth` (Deformable DETR). No target data enters that choice. Pass it to
the steps below as `YOLO_CHECKPOINT=<best.pt>` or `DDETR_CHECKPOINT=<model_best.pth>`. The adapted models are
different. They have no labeled validation set, so they are always read at the final epoch.

## 2. Main results

The main table adds one component per row.

| Row | Adds | Target labels used |
|---|---|---|
| Source | nothing, the unadapted detector | none |
| Self-training (`selftrain`) | every source box above the low gate is a pseudo-label | none |
| Trajectory-only (`traj_only`) | only trajectories of at least 12 frames are pseudo-labels | none |
| TRACE-U (`traceu`) | count loss, with the count read from the source detector's trajectories | none |
| TRACE (`trace`) | the annotated count per window | count |
| + GATER | tubelet re-scoring and density remap at test time | none |

### Step 1. Adapt

```bash
PAIR=cfc22_yolo YOLO_CHECKPOINT=<best.pt> bash experiments/run_ablation.sh      # the four training rows, one after another
PAIR=cfc22_ddetr STEPS="selftrain traj_only" bash experiments/run_ablation.sh   # a subset
PAIR=animaltrack_yolo SUBMIT=1 bash experiments/run_ablation.sh                 # one SLURM job per row
PAIR=ctc_hela_ddetr DRY_RUN=1 bash experiments/run_ablation.sh                  # print the commands only
```

`PAIR` is one of `cfc22_yolo`, `cfc22_ddetr`, `animaltrack_yolo`, `animaltrack_ddetr`,
`ctc_hela_yolo`, `ctc_hela_ddetr`. Runs go to `OUT_ROOT` (default `./runs/ablation`). Pseudo-labels
are selected once in the first epoch, and the final epoch is the reported model.

- **TRACE-U needs a count cache.** Dump the source detector on the adaptation videos (the Step 2
  call, on the adaptation domain), then

  ```bash
  python traceu_count_cache.py --dets-dir <source dump> --frames-root <frames> --domain <adaptation domain> \
      --ann-root <annotations> --out count_cache.json          # add --win 23 for Fluo-N2DL-HeLa
  COUNT_CACHE=count_cache.json PAIR=cfc22_yolo STEPS=traceu bash experiments/run_ablation.sh
  ```

- **Fluo-N2DL-HeLa has no TRACE row.** Its adaptation videos are unlabeled.

### Step 2. Dump and evaluate

One call writes the detections of a checkpoint and scores them (mAP50, HOTA). Run it for the source
checkpoint and for each adapted one. The source dump is the Source row and the reference for GATER.

```bash
# CFC22, YOLOv5
python predict.py --model-type yolo --checkpoint <ckpt> --yolo-base-checkpoint <source best.pt> \
    --domain kenai-channel --video-root $CFC22_ROOT/frames/cfc++ --annotations-root $CFC22_ROOT/annotations_mot \
    --image-size 896 --auto-frame-offset 10 --score-threshold 0.001 \
    --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
    --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 \
    --dump-detections <run>/dets --output-dir <run>/eval_raw --compute-metrics
```

For Deformable DETR, replace the first line with
`--model-type deformable_detr --checkpoint <ckpt> --ddetr-num-classes <C> --ddetr-num-queries 300`
and use image size 800. `experiments/eval_ddetr.sh` is this call for CFC22. Settings that change per dataset:

| Dataset | `--domain` | Frame offset | `--track-min-hits` | YOLOv5 image size | Def-DETR classes |
|---|---|---|---|---|---|
| CFC22 | `kenai-channel` | `--auto-frame-offset 10` | 4 | 896 | 1 |
| AnimalTrack | `test` | `--frame-offset 0` | 3 | 640 | 2 |
| Fluo-N2DL-HeLa | `Fluo-N2DL-HeLa_t3x2_eval` | `--frame-offset 0` | 4 | 896 | 1 |

### Step 3. GATER

```bash
# Deformable DETR only: per-frame NMS on every dump first, the source dump included
python nms_dump.py --dets-dir <run>/dets --out-dir <run>/nms --iou 0.25

# tubelet re-scoring      YOLOv5: --low 0.01 --nms 0     Deformable DETR: --low 0.1 --nms 0.5
python testtime_rescore.py rescore --dets-dir <run>/dets --out-dir <run>/rescored \
    --mode avg --k 5 --high 0.3 --low 0.01 --min-len 2 --gamma 1.0 --nms 0 --image-size 896

# density remap to the source detector's box density on the same videos
python testtime_rescore.py calibrate --dets-dir <run>/rescored --reference <source run>/dets \
    --out-dir <run>/gater --gates 0.3 0.1
```

### Step 4. Score

```bash
# mAP50 and HOTA of a dump: the Step 2 call with its first line and --dump-detections replaced
python predict.py --model-type detfile --detections-dir <run>/gater ... --output-dir <run>/eval_gater --compute-metrics

# D-ECE and box densities of any number of dumps
python evaluation/calibration_metrics.py --out <out> --ann <annotations>/<domain> --auto-offset 10 \
    --rows raw,gater --extra raw=yolo=<run>/dets --extra gater=yolo=<run>/gater
```

The scripts in `testtime_eval/` (`*_chain.sh` per dataset for YOLOv5, `ddetr_chain.sh <dataset>` for Deformable DETR) are the ones
that ran Steps 3 and 4 for every row of the paper. They carry the exact arguments, and they read the
paper's original run folders under `RUNS_ROOT`. The numbers they produced are cached in
`results/suppl_calib_rows.csv` (YOLOv5) and `results/suppl_calib_rows_nms025.csv` (Deformable DETR).

## 3. Other methods on the shared detector

`third_party/ddt_extra/` holds MIC, TITAN, WSCo, Adaptive Teacher and CGSA on the same Deformable
DETR source that TRACE starts from. DDT is the code base's own method. The setup script installs
them into `third_party/DDT`.

```bash
cd third_party/DDT
DATASET=cfc22 MODE=mic RECIPE=cal COUNT=0 SOURCE_CKPT=<model_best.pth> COCO_DIR=$DATA_ROOT/CFC22_COCO OUT_ROOT=<out> bash run_samebb.sh
```

- `MODE` is `mic`, `titan`, `ddt`, `wsco`, `at_sf`, `at`, `cgsa` or `cgsa_emafix`.
- `RECIPE=native` is each method's published configuration. `RECIPE=cal` uses the label-free density threshold and TRACE's learning rate.
- `COUNT=1` adds TRACE's count loss to the method (`models/count_port.py`). This gives the count-loss table of the paper.
- CGSA needs two external weight files, `HSA_CKPT` and `DINO_WEIGHTS`.

Evaluate each run with Steps 2 to 4 above. `experiments/slurm/sbatch_other_methods.sbatch` is the SLURM form.
`experiments/count_loss_other_methods/` scripts the 21 count-loss runs of the paper, and
`results/count_loss_other_methods.csv` holds their results.

## 4. Supplementary experiments

Each is a variation of Step 1. The `experiments/slurm/` scripts submit to SLURM, and most print their jobs without
submitting under `DRY_RUN=1`.

| Experiment | Script |
|---|---|
| Main rows as launched for the paper | `experiments/slurm/submit_main_rows.sh`, `experiments/slurm/submit_controls.sh`, `experiments/slurm/submit_ctc_hela.sh` |
| Re-selected pseudo-labels each epoch | `experiments/slurm/submit_label_refresh.sh` |
| Count anchors | `experiments/slurm/submit_count_anchors.sh` |
| Noise in the count | `experiments/slurm/submit_count_noise.sh` |
| Count loss without trajectories | `experiments/slurm/submit_count_only.sh` |
| Choice of tracker | `experiments/tracker_choice.sh` |
| Tracker hyperparameters | `experiments/slurm/submit_tracker_hparam.sh` |
| Re-scoring settings, chosen on the source validation set | `analysis/rescore_recipe_search_yolo.sh`, `analysis/rescore_recipe_search_ddetr.sh` |
| Calibrator comparison | `analysis/calibrators_trace_only.py`, `analysis/calibrators_per_experiment.py` |
| Pseudo-label pool against selected labels | `analysis/label_pool_vs_selected.py`, outputs in `results/` |

## Code map

| File | What it is |
|---|---|
| `detector_adapt_train.py` | The trainer. Pseudo-label selection, trajectory and count losses, for every row of the main table. `experiments/run_ablation.sh` calls it through `experiments/adapt.sh`, which sets what the rows share and runs `adapt_yolo_<dataset>.sh` or `adapt_ddetr_<dataset>.sh` for the dataset's recipe. |
| `predict.py` | Inference. Writes detection dumps and scores a checkpoint or a dump (mAP50, HOTA). |
| `pseudo_label_selection.py` | The trainer's pseudo-label selection, run offline on a detection dump. |
| `traceu_count_cache.py` | The per-window count that TRACE-U trains against, read from the source detector's trajectories. |
| `testtime_rescore.py` | GATER. `rescore` is the tubelet re-scoring and `calibrate` the density remap. |
| `nms_dump.py` | Per-frame NMS on a detection dump (Deformable DETR). |
| `box_ops.py` | Box operations the trainer and predictor import. |
| `paths.sh`, `paths.py` | Site paths, for shell and Python. |

| Folder | What it holds |
|---|---|
| `evaluation/` | Metrics. `eval_utils.py` (mAP50, tracking metrics) and `trackeval_utils.py` (HOTA through TrackEval) are behind `predict.py` and the trainer. `calibration_metrics.py` computes D-ECE and box densities of detection dumps. |
| `tracker/` | The trackers. `bytetrack.py` is the one used for pseudo-label selection and for evaluation, through `tracking_utils.py`. `kalman_mixture.py` and `slds.py` are the two alternatives of the tracker-choice experiment. `config.py` holds the defaults. |
| `experiments/` | Launch scripts, source-detector training, and `slurm/` for the cluster. |
| `testtime_eval/` | The chains that applied GATER and scored every row of the paper. |
| `analysis/` | Scripts behind the supplementary tables. |
| `configs/`, `setup/`, `environment/` | Source-detector configurations, data preparation, package versions. |
| `third_party/` | Setup and patches for Deformable DETR (DDT) and TrackEval, and the other methods on that detector. |
| `results/` | Cached result tables. |

## Not included

- Checkpoints, detection dumps, frames and annotations.
- CleanAdapt, and the methods run on their own backbones.

## Citation

```bibtex
@article{stathatos2026calibration,
  title   = {Calibration-Preserving Source-Free Detector Adaptation for Detection and Tracking in Low-{SNR} Video},
  author  = {Stathatos, Suzanne and Marks, Markus and Hobley, Michael and Perona, Pietro},
  journal = {arXiv preprint},
  year    = {2026}
}
```

<!-- TODO(release): fill in the arXiv number -->

## License

The code is released under the [MIT License](LICENSE). Deformable DETR (the DDT code base) and
TrackEval are cloned by `third_party/setup_third_party.sh` and carry their own licenses. Each dataset
is released under its own terms of use.
