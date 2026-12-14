# 3D-head experiment: which transformer encoder is best?

## Why

Until now every model was

    points -> DynamicVoxelVFE (VoxelNet PointNet, 128 ch) -> 3D encoder -> height collapse (10 -> 2,
    folded into 128 BEV channels) -> BaseBEVBackbone (2D conv, ~4-5M params) -> CenterHead (2D)

So the transformer was squeezed between two learned encoders: a point encoder in front and a 2D
conv backbone (about 6x larger than the attention part) behind. A result could not say much about
the transformer itself. The new pipeline is the one asked for:

    points -> voxel means -> transformer encoder -> CenterPoint head on the 3D grid

| part | before | now |
|---|---|---|
| point encoder | DynamicVoxelVFE (PointNet, 2 x 128) | VoxelMeanVFE: mean (x, y, z, intensity) per voxel, no parameters |
| embedding | inside the VFE | one linear 4 -> width: the encoder's own first layer (DSVT: `EMBED_DIM: 128`) |
| height | 10 -> 5 -> 2, folded into channels | kept: Z = 10 throughout (`KEEP_HEIGHT: True`) |
| 2D backbone | BaseBEVBackbone | none |
| head | CenterHead on 60 x 50 BEV | CenterHead3D on 120 x 100 x 10 voxels |
| augmentation | none | none (added later, once the best encoder is known) |

## CenterHead3D (overlay/pcdet/models/dense_heads/center_head_3d.py)

CenterPoint with one more dimension. A 3D Gaussian (peak 1) is drawn around each diver's centre
voxel; the head predicts that heatmap plus, at the centre voxel, the offset inside the voxel
(x, y, z), log box size and yaw (cos, sin). Same focal loss + L1 loss and the same weights as the 2D
head. Decoding keeps 3D local maxima, top 100 above score 0.3, then the same rotated NMS (0.1).
Gaussian radius: x/y as CenterPoint (min 2 cells); z = the same radius in metres, at least 1 cell.
Head: 3x3x3 conv to 64 channels, then per output 3x3x3 conv + BN + ReLU and a 3x3x3 output conv.

## Encoders (overlay/tools/cfgs/diver3d_models/h3d_*.yaml, identical except BACKBONE_3D)

| config | encoder | role |
|---|---|---|
| h3d_dsvt | DSVT, one stage (no pooling: pooling reduces height), 4 blocks, 128 ch | attention |
| h3d_sst | SST windows, 8 layers, 128 ch | attention |
| h3d_ptv3 | PTv3 U-Net (decoder returns every voxel), 128 ch out | attention |
| h3d_ptv3_points | the same PTv3, every point a token (1 cm grid), max-pooled onto the head grid | attention, point tokens |
| h3d_hybrid_rope / _cpe | sparse conv, then 2 global attention layers over all voxels | attention |
| h3d_dense_na | dense 3x3x3 neighborhood attention MetaFormer | attention |
| h3d_dense_hybrid | dense conv MetaFormer + global attention on the (1,4,4)-pooled grid | attention |
| h3d_sparseconv | Run A sparse conv, no height reduction | control (no attention) |
| h3d_dense_conv | MetaFormer, depthwise conv mixer (same skeleton as dense NA) | control |
| h3d_dense_densea | Run A layers as dense convs | control |
| h3d_dense_identity | MetaFormer, no mixer | floor |

Voxel or point tokens depends on the transformer, so each runs as it was designed: DSVT, SST, the
dense mixers and the hybrids need a grid (voxel tokens); PTv3 was built for point clouds, so it runs
both ways and h3d_ptv3 vs h3d_ptv3_points measures voxel vs point tokens with everything else equal.
Measured on 400 frames inside the crop: ~6,100 points vs ~1,600 voxels per frame (max 11,500 vs
2,800). PTv3's attention is local (patches of 48 along space-filling curves), so cost grows linearly
with the number of tokens, about 4x more here, not quadratically.

Not included: FSHNet (its own sparse 2D head and conv backbone; not a plain transformer encoder) and
PointPillars (pillars collapse height by construction, anchor head).

## Running

    bash scripts/setup_openpcdet.sh <data dir>     # once: links + registers the new modules
    tmux new -s h3d
    conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_h3d.sh

Sanity check (memorise ~105 frames) for every encoder first; then seed 666, epochs 1-12 of the
20-epoch schedule, tag runH. Results in logs/REPORT.md. Seeds 1234 / 2024 for the best few after.

## Pretrained encoders (scripts/queue_pre.sh, tag runP)

Question: does an encoder that already learned to read point clouds (from a big dataset) beat the
same encoder trained from scratch on Diver3D? Each pretrained run has a from-scratch twin that is
identical except for the starting weights. Only encoders with released weights can be tested; SST,
the dense mixers, the hybrids and our sparse conv have none.

| config | encoder (weights) | input | scratch twin |
|---|---|---|---|
| h3d_litept_pre | LitePT-S, 12.7M (nuScenes LiDAR segmentation, MIT) | 5 cm point tokens, xyz in m + intensity | h3d_litept |
| h3d_sonata_pre | Sonata PTv3, ~108M (self-supervised, mostly indoor scans, CC-BY-NC) | 2 cm point tokens; xyz centred, intensity as colour, normals 0 | h3d_sonata |
| h3d_dsvt_pre | DSVT, our h3d_dsvt shape (nuScenes DSVT-pillar detector) | same as h3d_dsvt | h3d_dsvt (runH) |
| h3d_ptv3nus_pre | PTv3-base, 46M (Pointcept's nuScenes LiDAR segmentation model) | as LitePT | h3d_ptv3nus |
| h3d_utonia_tiny_pre | Utonia-tiny, 9.3M (self-supervised on indoor + outdoor LiDAR + objects, CC-BY-NC) | 5 cm tokens; Utonia's outdoor recipe: xyz x 0.2, not centred, intensity as colour, normals 0 | h3d_utonia_tiny |
| h3d_utonia_small_pre | Utonia-small, 37M (same) | same | none |
| *_pre_lr2e-4 | as above, LR 2e-4 instead of 1e-3 | | |

- LitePT (CVPR 2026): U-Net, sparse conv in stages 1-3, attention with PointROPE in stages 4-5 (the
  multi-scale version of h3d_hybrid_rope). Its released nuScenes model takes exactly our numbers (xyz
  in metres, intensity in [0, 1] = nuScenes strength / 255, 5 cm grid), so everything loads.
  LitePT's Waymo detection checkpoint is not usable yet: its detection code is not released.
- PTv3-nuScenes: our PTv3 code is the same Pointcept version, so the released model loads into
  PTv3Backbone (PRETRAINED) with the nuScenes architecture; same input as LitePT. Pointcept's README
  warns some released PTv3 weights no longer match the current code; this one was checked tensor by
  tensor against our code (names and shapes, read from the file's index without downloading it).
- Utonia (Pointcept, 2026): Sonata's PTv3 plus 3D RoPE on the coordinates, trained on many kinds of
  point clouds at once. Run through the Sonata wrapper (MODEL: utonia).
- Sonata releases an encoder only (output at 1/16 resolution): each token gets all 5 stages
  concatenated (1232 channels), then a new Linear + BN + GELU to 128 for the head.
- DSVT: OpenPCDet's train.py --pretrained_model loads every tensor whose name and shape match: all
  attention, FFN and norm layers. The nuScenes model uses 2D (pillar) position embeddings and ours
  are 3D, so those, the input embedding and the head start from scratch.
- One LR for the whole model (adam_onecycle has no per-layer LR). The papers fine-tune the
  pretrained blocks about 10x slower than the new layers; the lr2e-4 runs approximate that.
- The released weights are downloaded by scripts/get_pretrained.sh into pretrained/ (git-ignored).
  Sonata's weights are CC-BY-NC: research use only.

    bash scripts/setup_openpcdet.sh <data dir>     # once: links + registers LitePTBackbone, SonataBackbone
    bash scripts/get_pretrained.sh                 # once
    tmux new -s pre
    conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_pre.sh
    bash scripts/queue_pre2.sh                     # afterwards: PTv3-nuScenes and Utonia

### First results (part 1, seed 666, epochs 6-12)

| config | AP3D@0.35 |
|---|---|
| h3d_litept_pre_lr2e-4 | **0.402** (best h3d model; also above the 2D-head baselines A 0.315 and Dense Run A 0.349) |
| h3d_litept_pre (LR 1e-3) | 0.289 |
| h3d_litept (scratch, LR 1e-3) | 0.262 |
| h3d_dsvt_pre (LR 1e-3) | 0.109 (scratch h3d_dsvt: 0.140) |

LR changed together with the weights, so part 2 (scripts/queue_pre2.sh) runs every pretrained encoder
at LR 2e-4 next to the same network from scratch at LR 2e-4, plus h3d_litept_lr2e-4 as the control.
Sonata ran out of memory on the 16 GB GPU in part 1: without flash-attn, PTv3/Sonata built the full
score matrix of every 1024-point patch. Both now use torch's fused scaled_dot_product_attention
(same result to 1e-7, checked on CPU), and Sonata reruns in part 2.

### Part 2 results (seed 666, epochs 6-12, LR 2e-4, AP3D@0.35)

| encoder | pretrained | from scratch | gain |
|---|---|---|---|
| PTv3-nuScenes (46M) | **0.450** | 0.369 | +0.081 |
| Sonata (108M) | 0.412 | 0.311 | +0.101 |
| Utonia-tiny (9.3M) | 0.411 | 0.305 | +0.106 |
| LitePT-S (12.7M) | 0.402 | 0.341 | +0.061 |
| DSVT | 0.111 | 0.140 (LR 1e-3) | none |

- Pretraining helped all four point-token encoders. One seed each, so the order among them is not settled.
- LR matters by itself: LitePT from scratch went from 0.262 (LR 1e-3) to 0.341 (LR 2e-4). All runH
  encoders were trained at 1e-3, so their ranking has to be redone.
- Utonia-small failed the sanity check at LR 1e-3 (APBEV@0.35 0.11) and passes at 2e-4 (0.99).

### Confirming the winner (scripts/queue_confirm.sh)

Seeds 1234 and 2024 for PTv3-nuScenes (pretrained and scratch) and pretrained Utonia-tiny; the first
real Utonia-small run; and h3d_ptv3, h3d_hybrid_rope, h3d_sparseconv at LR 2e-4 (seed 666).

    bash scripts/setup_openpcdet.sh <data dir>     # once: links the new configs
    tmux new -s confirm
    conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_confirm.sh

Results (AP3D@0.35, epochs 6-12, LR 2e-4):

| config | 666 | 1234 | 2024 | mean ± std |
|---|---|---|---|---|
| h3d_ptv3nus_pre | 0.450 | 0.413 | 0.428 | 0.430 ± 0.018 |
| h3d_ptv3nus (scratch) | 0.369 | 0.416 | 0.384 | 0.390 ± 0.024 |
| h3d_utonia_tiny_pre | 0.411 | 0.406 | 0.439 | 0.418 ± 0.018 |
| h3d_utonia_small_pre | 0.466 | | | |

| scratch encoder, seed 666 | LR 1e-3 | LR 2e-4 |
|---|---|---|
| h3d_ptv3 | 0.236 | 0.235 |
| h3d_hybrid_rope | 0.233 | 0.236 |
| h3d_sparseconv | 0.177 | 0.120 |

- PTv3's gain from pretraining is +0.04 on average, half of what seed 666 showed, zero on seed 1234, and
  zero at AP3D@0.50 (0.062 vs 0.063). Likely real, not proven with three seeds.
- The lower LR did not help these three voxel-token encoders (it helped LitePT), and their order stayed the
  same, so the dense encoders (not tested at 2e-4) are not rerun for now.
- h3d_ptv3 and h3d_ptv3nus from scratch are 0.235 and 0.390. They differ in token size (0.1 x 0.1 x 0.5 m
  vs 5 cm), model size and input scaling together, so the cause is not separated yet.

### Utonia, three seeds (scripts/queue_utonia.sh)

Pretrained Utonia-small seeds 1234 / 2024, Utonia-small from scratch on all three seeds, and Utonia-tiny
from scratch seeds 1234 / 2024.

    tmux new -s utonia
    conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_utonia.sh
