# diver3d-sva

Transformer encoders for **diver detection from 3D sonar**, evaluated
on the [Diver3D](#data) dataset and built on
[OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

The goal is a controlled comparison: keep the input and the detection head fixed, swap only the
3D encoder, and find out which encoder works best and whether pretraining helps. The current pipeline is

    sonar points -> 3D encoder (transformer) -> CenterPoint head on a 3D grid

with no bird's-eye-view (BEV) backbone ([plan and details](docs/HEAD3D_PLAN.md)).

## Status (December 2026)

Work in progress. The best results come from pretrained encoders fine-tuned on Diver3D:
**AP3D@0.35 of 0.42-0.43 over three seeds**, against 0.349 for the best earlier model with a BEV
backbone and a 2D head (dense 3D convolution, "Dense Run A", also three seeds).

Encoders with released pretrained weights, against the same network trained from scratch (LR 2e-4;
mean ± standard deviation over the seeds):

| Encoder | Pretrained on | Parameters | Pretrained | From scratch |
|---|---|---|---|---|
| PTv3 | nuScenes LiDAR segmentation | 46M | **0.430 ± 0.018** (3 seeds) | 0.390 ± 0.024 (3 seeds) |
| Utonia-tiny | self-supervised, indoor + outdoor + objects | 9.3M | **0.418 ± 0.018** (3 seeds) | 0.308 ± 0.007 (3 seeds) |
| Utonia-small | as Utonia-tiny | 37M | **0.434 ± 0.028** (3 seeds) | 0.328 ± 0.005 (3 seeds) |
| Sonata | self-supervised, mostly indoor scans | 108M | 0.412 (1 seed) | 0.311 (1 seed) |
| LitePT-S | nuScenes LiDAR segmentation | 12.7M | 0.402 (1 seed) | 0.341 (1 seed) |

How to read these numbers:

- AP3D@0.35 on the validation split (every 4th frame), averaged over epochs 6-12. Training stops at
  epoch 12 of a 20-epoch schedule. These are not test-set results.
- One-seed results can move by several hundredths (pretrained PTv3: 0.413 to 0.450).
- The three pretrained models with 3 seeds are tied. Utonia's pretraining adds about +0.11 on every seed;
  PTv3's adds +0.04 on average, nothing on one of the three seeds, and nothing at AP3D@0.50.
- DSVT's nuScenes weights did not help (0.111 pretrained, 0.140 from scratch at LR 1e-3).
- Without pretraining, the smaller encoders on 0.1 x 0.1 x 0.5 m voxels score 0.24 or less. Global
  attention on top of sparse convolution helps there (0.236 against 0.120 at LR 2e-4, 0.233 against
  0.177 at 1e-3, one seed each).

**All results, decisions and open plans: [docs/RESULTS.md](docs/RESULTS.md).** Next: more seeds for the
remaining encoders, a pretrained CNN in this pipeline, then data augmentation and a full-rotation head.

## What is in this repo

This repo holds only the code that is specific to Diver3D. OpenPCDet and the data
are fetched separately.

```
overlay/                     files linked into OpenPCDet at the same paths
  pcdet/datasets/diver3d/    Diver3DDataset: loads frames, scores with the official evaluator
  pcdet/models/backbones_3d/ the encoders
    ptv3_backbone.py, ptv3/                    PTv3 (vendored Pointcept code)
    litept_backbone.py, litept/                LitePT (vendored)
    sonata_backbone.py, sonata/, utonia/       Sonata and Utonia (vendored)
    sst_backbone.py                            SST-style window attention
    sonar_sparse_middle.py                     sparse convolution
    sonar_hybrid_middle.py                     sparse convolution, then global attention
    dense_mixer_middle.py                      dense MetaFormer variants
  pcdet/models/dense_heads/center_head_3d.py   CenterHead3D: CenterPoint on a 3D grid
  tools/cfgs/dataset_configs/diver3d_dataset.yaml   crop, voxel size, splits
  tools/cfgs/diver3d_models/ one config per model
docs/                        experiment plans and results
zeroshot/                    run pretrained LiDAR checkpoints on Diver3D, with results
scripts/setup_openpcdet.sh   installs OpenPCDet, links overlay/, links the data
scripts/get_pretrained.sh    downloads the pretrained encoder weights (not stored in this repo)
scripts/queue_*.sh           the experiment queues
scripts/report.py            collects all scores into logs/REPORT.md
```

## Data

Diver3D is the dataset of the 3D sonar diver detection challenge at the
[MaCVi workshop](https://macvi.org/), WACV 2027: sparse 3D sonar point clouds from
Blue Grotto, Florida, with full-SO(3) (9-DoF) diver boxes. Get it through the
challenge; it is **not** redistributed here. Its own `FORMAT.md` and `METRICS.md`
describe the point and box format and the metrics.

Keep the dataset folder (`diver3d_v2/`, the one containing `splits.json`) as
downloaded; the setup script only links to it.

## Setup

Requires Linux, an NVIDIA GPU, and a Python environment with PyTorch and
[spconv](https://github.com/traveller59/spconv) matching your CUDA version
(see OpenPCDet's [install guide](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md)).

```bash
git clone https://github.com/Kaiserxr/diver3d-sva.git
cd diver3d-sva
bash scripts/setup_openpcdet.sh /path/to/diver3d_v2
cd third_party/OpenPCDet && pip install --no-build-isolation -e .
```

The setup script:

1. clones OpenPCDet into `third_party/OpenPCDet`, pinned to commit `233f849`;
2. links the files under `overlay/` into it;
3. registers `Diver3DDataset` in OpenPCDet's dataset list;
4. replaces `np.int` / `np.float`, which numpy ≥ 1.24 removed;
5. links the dataset to `third_party/OpenPCDet/data/diver3d`.

It is safe to run again.

For a complete walkthrough on a fresh Ubuntu machine without admin rights
(conda, CUDA toolkit, an RTX 50-series / Blackwell GPU, tmux), see
[LAB_RUNBOOK.md](LAB_RUNBOOK.md). `python scripts/check_gpu_stack.py` checks
the GPU software stack, and `python scripts/check_dataset.py` checks data loading.

## Training and evaluation

```bash
bash scripts/train.sh pointpillar my_run --num_epochs_to_eval 20      # train, then score every epoch
```

`scripts/train.sh` wraps OpenPCDet's `train.py`. It fixes the seed, refuses to reuse
a run tag, and writes a log in `logs/` that records the git commit and exact command.
To score a single checkpoint, run from `third_party/OpenPCDet/tools`:

```bash
python test.py --cfg_file cfgs/diver3d_models/pointpillar.yaml --ckpt <checkpoint.pth>
```

Configs in `overlay/tools/cfgs/diver3d_models/`:

| Config | What |
|---|---|
| `h3d_*` | current pipeline: encoder + `CenterHead3D`, no BEV backbone ([docs/HEAD3D_PLAN.md](docs/HEAD3D_PLAN.md)) |
| `h3d_*_pre` | the same, starting from pretrained encoder weights (run `scripts/get_pretrained.sh` first) |
| `*_lr2e-4` | the same at LR 2e-4 instead of 1e-3 |
| `pointpillar` | PointPillars baseline (yaw-only anchors) |
| `centerpoint_sparseconv` | Run A: sparse 3D conv middle stage + BEV backbone + 2D CenterHead |
| `dsvt_voxel`, `ptv3_voxel`, `sst_voxel` | Runs B-D: Run A with the middle stage swapped ([docs/DSVT_PLAN.md](docs/DSVT_PLAN.md)) |
| `hybrid_*`, `dense_*` | later middle stages in the Run A pipeline ([hybrid](docs/HYBRID_PLAN.md), [dense](docs/DENSE_PLAN.md)) |
| `*_overfit` | sanity checks: train and evaluate on the same 105 training frames |

For example, to fine-tune the pretrained PTv3:

```bash
bash scripts/get_pretrained.sh ptv3
PCDET_STOP_EPOCH=12 bash scripts/train.sh h3d_ptv3nus_pre_lr2e-4 my_run --num_epochs_to_eval 20
```

Evaluation writes predictions in the Diver3D submission format and scores them
with the dataset's official `tools/diver3d_eval.py` (SDS, mAP3D, AP3D, AOE3D, …).
By default the validation set is subsampled to every 4th frame for fast
per-epoch checkpoint selection; set `SUBSAMPLE.test: 1` for the full split.

## Known limitations

- **Yaw-only boxes.** `Diver3DDataset` converts each SO(3) ground-truth box to
  its tightest yaw-only box, as standard LiDAR detectors expect. Pitch and roll are
  therefore not learned, which caps AP3D and AOE3D. A full-rotation (6D) head is
  planned.
- **Yaw-only ceiling.** Even the tightest upright box placed perfectly on every
  diver scores only AP3D@0.35 = 0.936, AP3D@0.50 = 0.658 and AOE3D = 65.0° on val,
  measured with the official evaluator on those oracle boxes.
- **Empty frames skipped in training.** OpenPCDet's `DatasetTemplate` skips training
  frames without boxes; about 27% of Diver3D frames contain no diver.
- **Seeds.** OpenPCDet hard-codes seed 666; the setup script patches `train.py` to read
  `$PCDET_SEED` instead, and `SEED=1234 bash scripts/train.sh ...` sets it.
- **Validation only.** Diver3D test labels are withheld, so all results here
  are on the validation split.

## Branches

`main` holds stable code. Experiments are developed on `exp/*` branches and merged
when they work.

## Acknowledgements

- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) (Apache-2.0), which provides the detectors, including DSVT.
- [Pointcept](https://github.com/Pointcept/Pointcept) (MIT): Point Transformer V3, vendored in
  `overlay/pcdet/models/backbones_3d/ptv3/` with its licence, and its nuScenes weights.
- LitePT (MIT), Sonata and Utonia (code Apache-2.0): vendored under
  `overlay/pcdet/models/backbones_3d/` with their licences. The Sonata and Utonia **weights** are
  CC-BY-NC: non-commercial use only.
- SST ([Fan et al., CVPR 2022](https://arxiv.org/abs/2112.06375)): `sst_backbone.py` re-implements its
  core mechanism; differences are listed at the top of that file.
- Diver3D, derived from [uScenes](https://github.com/era-research-lab/uScenes).
  If you use the data, cite the dataset authors as described in its README.
