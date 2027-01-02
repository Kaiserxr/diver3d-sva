# Results log (all experiments)

The single place where every result, decision and open plan is written down. Update it whenever a
queue finishes. Raw per-run numbers come from `logs/REPORT.md` on the lab PC (written by
`scripts/report.py`); this file copies them so they survive outside the lab machine.

Common protocol unless noted: Diver3D validation split (every 4th frame), AP3D@0.35 averaged over
epochs 6-12, training stopped at epoch 12 of a 20-epoch one-cycle schedule, batch 4, no augmentation,
yaw-only boxes. "3 seeds" = 666 / 1234 / 2024, mean ± std (ddof 1). "vs A" = difference to sparse Run A
(0.315); `*` = difference larger than both models' seed std. near / far = diver < 2 m / >= 2 m from the
sonar; centre / off = < 15 / >= 15 deg off the beam axis. h = hours per run on the RTX 5080.

Last updated: 2027-01-02 (first fusion runs, 1 seed; best sonar model is still 6D head + copy-paste, 3 seeds: 0.650+-0.009).

## Headline

| Pipeline | Best model | AP3D@0.35 |
|---|---|---|
| 1: encoder -> BEV backbone -> 2D CenterHead | Dense Run A (dense conv, bf16) | 0.349 ± 0.013 (3 seeds) |
| 2: encoder -> CenterHead3D, no BEV backbone | pretrained Utonia-tiny / Sonata / Utonia-small, augmentation + EMA | 0.577 ± 0.044 / 0.576 ± 0.014 / 0.569 ± 0.011 (3 seeds each, tied) |

## Pipeline 1 (BEV pipeline), 3 seeds, LR 1e-3

Source: the dense-attention report (PDF, `dense_attention_report.pdf`, kept by the student, not in the
repo). Setup: OpenPCDet 233f849, DynamicVoxelVFE 128 ch, grid 120x100x10 (0.1 x 0.1 x 0.5 m),
2-level BEV backbone (768 ch, 60x50), CenterHead yaw only. Sparse Run A reproduces the SonarVoxNet
paper (Table III: 0.319).

| model | AP3D@0.35 | vs A | AP3D@0.50 | SDS | near | far | centre | off | recall | precision | h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense Run A, bf16 + compile | **0.349 ± 0.013** | +0.034 | 0.055 ± 0.004 | 0.441 ± 0.009 | 0.123 | 0.378 | 0.386 | 0.289 | 0.530 | 0.467 | 0.7 |
| Dense Run A, fp32 | 0.327 ± 0.025 | +0.012 | 0.054 ± 0.007 | 0.430 ± 0.014 | 0.108 | 0.367 | 0.391 | 0.255 | 0.498 | 0.479 | 2.2 |
| Sparse Run A (baseline) | 0.315 ± 0.035 | | 0.047 ± 0.011 | 0.423 ± 0.018 | 0.107 | 0.343 | 0.379 | 0.246 | 0.484 | 0.467 | 0.5 |
| Hybrid RoPE | 0.310 ± 0.027 | -0.005 | 0.042 ± 0.003 | 0.424 ± 0.013 | | | | | 0.498 | 0.424 | 2.5 |
| Control-RF | 0.305 ± 0.007 | -0.010 | 0.043 ± 0.001 | 0.418 ± 0.006 | | | | | 0.477 | 0.445 | 0.6 |
| Hybrid CPE | 0.298 ± 0.015 | -0.017 | 0.039 ± 0.004 | 0.416 ± 0.009 | | | | | 0.469 | 0.450 | 2.5 |
| PTv3 (Run C) | 0.290 ± 0.023 | -0.025 | 0.040 ± 0.005 | 0.411 ± 0.011 | | | | | 0.465 | 0.457 | 1.4 |
| DSVT (Run B) | 0.289 ± 0.029 | -0.025 | 0.038 ± 0.007 | 0.407 ± 0.014 | | | | | 0.480 | 0.432 | 1.2 |
| Dense: conv mixer | 0.284 ± 0.054 | -0.030 | 0.046 ± 0.009 | 0.411 ± 0.033 | 0.121 | 0.299 | 0.296 | 0.244 | 0.423 | 0.520 | 4.2 |
| Dense: neighborhood attention | 0.256 ± 0.037 | -0.059* | 0.040 ± 0.008 | 0.386 ± 0.026 | 0.098 | 0.278 | 0.277 | 0.216 | 0.390 | 0.502 | 2.0 |
| Dense: identity (floor) | 0.246 ± 0.005 | -0.068* | 0.044 ± 0.004 | 0.392 ± 0.006 | 0.098 | 0.270 | 0.277 | 0.199 | 0.383 | 0.523 | 1.3 |
| FSHNet (CVPR 2025) | 0.240 ± 0.017 | -0.075* | 0.037 ± 0.003 | 0.387 ± 0.010 | | | | | 0.450 | 0.438 | 2.6 |
| Dense: conv + global attention | 0.165 ± 0.047 | -0.150* | 0.030 ± 0.010 | 0.308 ± 0.088 | 0.071 | 0.176 | 0.191 | 0.131 | 0.255 | 0.507 | 4.6 |
| SST (Run D) | 0.159 ± 0.102 | -0.156* | 0.021 ± 0.014 | 0.335 ± 0.054 | | | | | 0.312 | 0.313 | 1.3 |
| PointPillars, scratch (1 seed) | 0.190 | | 0.018 | 0.370 | | | | | | | |

Per seed (666 / 1234 / 2024): sparse A 0.348 / 0.318 / 0.279; dense A fp32 0.345 / 0.337 / 0.298;
dense A bf16 0.361 / 0.350 / 0.335. Single-seed extras (666): sparse A 12 epochs 0.346, LR 2e-3 0.353,
LR 5e-4 0.308. Zero-shot (pretrained KITTI / nuScenes detectors, no training on Diver3D): ~0.000
(`zeroshot/BENCHMARK_zeroshot.md`).

Findings: dense conv slightly beats sparse conv (more recall, better far range); dense attention does
not beat conv; removing attention at test time drops attention models to ~0 (they use it, but it does
not generalise from 21 training scenes); across ~15 attention variants none beats sparse conv.

## Pipeline 2 (3D head, docs/HEAD3D_PLAN.md)

### Pretrained encoders vs the same network from scratch, LR 2e-4

| encoder | params | start | seeds | AP3D@0.35 | vs A | AP3D@0.50 | SDS | near | far | centre | off | recall | precision | h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Utonia-small | 37M | pretrained | 3 | **0.434 ± 0.028** | +0.119* | 0.062 ± 0.005 | 0.488 ± 0.013 | 0.123 | 0.475 | 0.471 | 0.344 | 0.616 | 0.585 | 3.6 |
| Utonia-small | 37M | scratch | 3 | 0.328 ± 0.005 | +0.013 | 0.041 ± 0.001 | 0.429 ± 0.003 | 0.088 | 0.362 | 0.373 | 0.257 | 0.476 | 0.573 | 3.6 |
| PTv3-nuScenes | 46M | pretrained | 3 | **0.430 ± 0.018** | +0.115* | 0.062 ± 0.010 | 0.483 ± 0.011 | 0.120 | 0.477 | 0.474 | 0.341 | 0.619 | 0.555 | 3.9 |
| PTv3-nuScenes | 46M | scratch | 3 | 0.390 ± 0.024 | +0.075* | 0.063 ± 0.005 | 0.464 ± 0.012 | 0.123 | 0.416 | 0.400 | 0.328 | 0.564 | 0.557 | 3.9 |
| Utonia-tiny | 9.3M | pretrained | 3 | **0.418 ± 0.018** | +0.104* | 0.056 ± 0.008 | 0.480 ± 0.009 | 0.106 | 0.465 | 0.469 | 0.331 | 0.607 | 0.566 | 3.0 |
| Utonia-tiny | 9.3M | scratch | 3 | 0.308 ± 0.007 | -0.007 | 0.035 ± 0.003 | 0.418 ± 0.003 | 0.081 | 0.344 | 0.368 | 0.234 | 0.465 | 0.552 | 3.0 |
| Sonata | 108M | pretrained | 3 | **0.417 ± 0.013** | +0.102* | 0.072 ± 0.011 | 0.482 ± 0.007 | 0.149 | 0.444 | 0.421 | 0.357 | 0.584 | 0.601 | 11.2 |
| Sonata | 108M | scratch | 1 | 0.311 | -0.004 | 0.043 | 0.427 | 0.113 | 0.329 | 0.352 | 0.240 | 0.497 | 0.528 | 10.0 |
| LitePT-S | 12.7M | pretrained | 3 | 0.379 ± 0.022 | +0.064* | 0.066 ± 0.006 | 0.471 ± 0.011 | 0.108 | 0.425 | 0.435 | 0.296 | 0.577 | 0.538 | 2.7 |
| LitePT-S | 12.7M | scratch | 1 | 0.341 | +0.026 | 0.054 | 0.442 | 0.098 | 0.376 | 0.375 | 0.266 | 0.481 | 0.580 | 2.7 |
| DSVT | | pretrained | 1 | 0.111 | -0.204 | 0.005 | 0.323 | 0.025 | 0.124 | 0.131 | 0.083 | 0.252 | 0.374 | 2.1 |

Per seed AP3D@0.35 (666 / 1234 / 2024): Utonia-small pre 0.466 / 0.412 / 0.424, scratch 0.323 / 0.328 /
0.333; PTv3-nuScenes pre 0.450 / 0.413 / 0.428, scratch 0.369 / 0.416 / 0.384; Utonia-tiny pre 0.411 /
0.406 / 0.439, scratch 0.305 / 0.303 / 0.316. Sonata pre 0.412 / 0.432 / 0.407 (11-14 h per run);
LitePT-S pre 0.402 / 0.360 / 0.374 (seed 666 was its best seed). Scratch: seed 666 only.

Gain from pretraining (paired by seed): Utonia-small +0.143 / +0.084 / +0.091; Utonia-tiny +0.106 /
+0.103 / +0.123; PTv3-nuScenes +0.081 / -0.003 / +0.044 (and none at AP3D@0.50).

### Pretrained at LR 1e-3 (first attempt, seed 666)

| model | AP3D@0.35 | AP3D@0.50 | SDS |
|---|---|---|---|
| LitePT-S pretrained | 0.289 | 0.034 | 0.415 |
| LitePT-S scratch | 0.262 | 0.038 | 0.401 |
| DSVT pretrained | 0.109 | 0.006 | 0.327 |

### Encoders from scratch (no released weights), seed 666

| encoder | LR | AP3D@0.35 | vs A | AP3D@0.50 | SDS | near | far | centre | off | recall | precision | h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PTv3 (ours, 0.1x0.1x0.5 m voxels) | 1e-3 | 0.236 | -0.079 | 0.034 | 0.381 | 0.044 | 0.268 | 0.303 | 0.161 | 0.389 | 0.499 | 2.3 |
| PTv3 (ours) | 2e-4 | 0.235 | -0.080 | 0.034 | 0.378 | 0.042 | 0.267 | 0.281 | 0.175 | 0.379 | 0.501 | 2.3 |
| hybrid RoPE | 1e-3 | 0.233 | -0.082 | 0.028 | 0.386 | 0.039 | 0.275 | 0.285 | 0.174 | 0.429 | 0.435 | 1.9 |
| hybrid RoPE | 2e-4 | 0.236 | -0.079 | 0.025 | 0.379 | 0.040 | 0.287 | 0.265 | 0.168 | 0.420 | 0.438 | 1.9 |
| dense conv mixer | 1e-3 | 0.219 | -0.096 | 0.023 | 0.374 | 0.065 | 0.238 | 0.224 | 0.179 | 0.376 | 0.459 | 8.7 |
| dense hybrid | 1e-3 | 0.214 | -0.101 | 0.026 | 0.367 | 0.045 | 0.245 | 0.247 | 0.167 | 0.350 | 0.534 | 10.5 |
| hybrid CPE | 1e-3 | 0.214 | -0.101 | 0.024 | 0.376 | 0.052 | 0.249 | 0.223 | 0.171 | 0.433 | 0.398 | 1.9 |
| Dense Run A layers | 1e-3 | 0.195 | -0.120 | 0.028 | 0.364 | 0.030 | 0.231 | 0.259 | 0.137 | 0.350 | 0.428 | 2.5 |
| PTv3, point tokens (1 cm) | 1e-3 | 0.178 | -0.137 | 0.013 | 0.355 | 0.073 | 0.183 | 0.172 | 0.150 | 0.360 | 0.398 | 2.8 |
| sparse conv | 1e-3 | 0.177 | -0.138 | 0.017 | 0.358 | 0.039 | 0.203 | 0.224 | 0.111 | 0.351 | 0.394 | 1.7 |
| sparse conv | 2e-4 | 0.120 | -0.195 | 0.009 | 0.322 | 0.034 | 0.136 | 0.160 | 0.080 | 0.290 | 0.336 | 1.7 |
| dense neighborhood attention | 1e-3 | 0.145 | -0.170 | 0.012 | 0.336 | 0.033 | 0.167 | 0.160 | 0.107 | 0.271 | 0.443 | 5.7 |
| DSVT | 1e-3 | 0.140 | -0.175 | 0.010 | 0.334 | 0.017 | 0.165 | 0.147 | 0.110 | 0.299 | 0.370 | 2.1 |
| SST | 1e-3 | 0.099 | -0.216 | 0.005 | 0.307 | 0.027 | 0.110 | 0.136 | 0.063 | 0.251 | 0.346 | 2.3 |
| dense identity (floor) | 1e-3 | 0.084 | -0.231 | 0.002 | 0.304 | 0.023 | 0.089 | 0.088 | 0.068 | 0.261 | 0.221 | 4.8 |

### Protocol tests (2026-12-16), Utonia-tiny pretrained, LR 2e-4, seed 666

| run | epochs scored | AP3D@0.35 | AP3D@0.50 | SDS | recall | precision | h |
|---|---|---|---|---|---|---|---|
| baseline (runP, stop at 12) | 6-12 | 0.411 | 0.064 | 0.480 | | | 3.0 |
| full 20 epochs (runQ), same run | 6-12 | 0.408 | 0.061 | 0.475 | | | 5.0 |
| full 20 epochs (runQ), end of schedule | 16-20 | 0.346 | 0.050 | 0.440 | 0.457 | 0.675 | 5.0 |
| keep empty frames (_empty, runP) | 6-12 | 0.374 | 0.048 | 0.451 | 0.501 | 0.678 | 10.0 |

runQ per epoch: 0.417 0.517 0.403 0.409 0.519 | 0.300 0.369 0.479 0.400 0.432 0.458 0.422 | 0.404 0.396
0.367 0.374 0.367 0.345 0.315 0.327.

- runQ reproduces runP over epochs 6-12 (0.408 vs 0.411): the bench is repeatable.
- **Training to the end of the schedule hurts** (0.346 at epochs 16-20): the model overfits the 21
  training scenes and gets more cautious (precision up, recall down). Stop at 12 stays.
- **Epoch-to-epoch noise is large** (0.30 to 0.48 between neighbouring epochs): single-epoch numbers
  mean little; averaging 6-12 is needed. Weight EMA (used by APC_TDC) should smooth this.
- **Keeping empty frames: -0.037 at the 0.3 cut-off**, again precision up / recall down. At a 0.1
  cut-off its epoch-12 checkpoint is better than the baseline's (0.473 vs 0.424), but that is one
  epoch of a noisy curve. Not adopted for now; recheck once evaluation uses the 0.1 cut-off.

### Score cut-off 0.1 instead of 0.3 (epoch-12 checkpoints only, rescore_threshold.sh)

AP3D@0.35, mean over seeds 666 / 1234 / 2024 at epoch 12, cut-off 0.3 -> 0.1:

| model | 0.3 | 0.1 | gain |
|---|---|---|---|
| Sonata pre | 0.417 | **0.491** | +0.074 |
| Utonia-small pre | 0.431 | **0.488** | +0.057 |
| PTv3-nuScenes pre | 0.422 | 0.462 | +0.040 |
| Utonia-tiny pre | 0.406 | 0.458 | +0.052 |

Every run gains (+0.03 to +0.09; AP3D@0.50 +0.003 to +0.01; TPs +10-30%). The order of the top
models shifts a little (Sonata gains most), so the 0.3 cut-off was hiding real detections.
Per run: Sonata pre s666 0.431->0.506, s1234 0.408->0.469, s2024 0.411->0.497; Utonia-small pre s666 0.441->0.503,
s1234 0.433->0.476, s2024 0.419->0.484; PTv3-nuScenes pre s666 0.390->0.418, s1234 0.398->0.441,
s2024 0.477->0.528; Utonia-tiny pre s666 0.342->0.424, s1234 0.415->0.456, s2024 0.461->0.493;
Utonia-tiny pre _empty s666 0.363->0.473.

### Augmentation and weight EMA (2026-12-16, scripts/queue_aug.sh), Utonia-tiny pre, LR 2e-4, seed 666

Augmentation = y-mirror (random_world_flip along x), yaw +-5 deg, height shift std 0.15 m. EMA = weight
EMA decay 0.999, evaluated with the EMA weights. Epochs 6-12, main columns at cut-off 0.3 (0.1 runs
filtered to > 0.3, identical to running at 0.3); "cut 0.1" = same predictions unfiltered.

| run | AP3D@0.35 | vs runP s666 | AP3D@0.50 | SDS | near | off | recall | precision | cut 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| baseline runP s666 (cut-off 0.3) | 0.411 | | 0.064 | 0.480 | 0.106 | 0.331 | | | n/a |
| _cut01 (baseline retrained, eval at 0.1) | 0.427 | +0.016 | 0.051 | 0.487 | 0.083 | 0.337 | 0.631 | 0.550 | 0.458 |
| _ema | 0.462 | +0.051 | 0.059 | 0.502 | 0.108 | 0.354 | 0.645 | 0.582 | 0.502 |
| _aug | 0.544 | +0.133 | 0.122 | 0.557 | 0.324 | 0.496 | 0.731 | 0.600 | 0.573 |
| **_aug_ema** | **0.628** | **+0.217** | **0.131** | **0.594** | **0.401** | **0.586** | **0.772** | **0.655** | **0.652** |

(far / centre for _aug_ema: 0.617 / 0.574; _aug 0.526 / 0.525; _ema 0.514 / 0.549; _cut01 0.474 / 0.481.)

- Augmentation is by far the biggest single gain found so far (+0.13, ~5-9x the seed std of 0.015-0.028).
  Recall and precision both rise, AP3D@0.50 doubles (0.06 -> 0.12), near-range divers 0.11 -> 0.32.
- EMA alone helps a little (+0.05, about 2 seed std); on top of augmentation it adds another +0.08.
- _cut01 vs runP (same config, different run): +0.016, i.e. run-to-run noise at a fixed seed.
- Caveat: one seed, one encoder. Next: confirm with seeds 1234 / 2024, then the encoder comparison has to
  be rerun with augmentation + EMA for every encoder (the recipe must be the same for all).

Confirmed with 3 seeds (2026-12-17, queue_aug_all.sh stage 1). Utonia-tiny pre _aug_ema vs the plain
Utonia-tiny pre runs of the same seeds:

| seed | plain | aug + EMA | gain |
|---|---|---|---|
| 666 | 0.411 | 0.628 | +0.217 |
| 1234 | 0.406 | 0.550 | +0.144 |
| 2024 | 0.439 | 0.553 | +0.114 |
| **mean** | **0.418 ± 0.018** | **0.577 ± 0.044** | **+0.158** |

3 seeds: AP3D@0.50 0.114 ± 0.015 (plain 0.056), SDS 0.572 ± 0.020 (0.480), near 0.349, far 0.567,
centre 0.558, off 0.528, recall 0.748 (0.607), precision 0.618 (0.566); cut 0.1 0.600 ± 0.045.
Per seed AP3D@0.50 0.131 / 0.103 / 0.107. Seed 666 was the lucky one: the real gain is ~+0.16, not
+0.22, but it is positive on every seed and ~4x the larger seed std.

### Encoder comparison with augmentation + EMA (2026-12-18, queue_aug_all.sh), LR 2e-4, 3 seeds

Same recipe for every encoder. Main columns at cut-off 0.3. Sonata finished 2026-12-19.

| encoder (pretrained) | AP3D@0.35 | without aug + EMA | gain | AP3D@0.50 | SDS | near | far | centre | off | recall | precision | cut 0.1 | h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Utonia-tiny (9.3M) | **0.577 ± 0.044** | 0.418 | +0.158 | 0.114 ± 0.015 | 0.572 | 0.349 | 0.567 | 0.558 | 0.528 | 0.748 | 0.618 | 0.600 ± 0.045 | 3.0 |
| Utonia-small (37M) | **0.569 ± 0.011** | 0.434 | +0.135 | 0.109 ± 0.006 | 0.568 | 0.313 | 0.552 | 0.541 | 0.518 | 0.756 | 0.608 | 0.590 ± 0.009 | 3.6 |
| PTv3-nuScenes (46M) | 0.544 ± 0.017 | 0.430 | +0.113 | 0.110 ± 0.011 | 0.558 | 0.320 | 0.533 | 0.565 | 0.465 | 0.711 | 0.618 | 0.575 ± 0.017 | 3.9 |
| LitePT-S (12.7M) | 0.519 ± 0.008 | 0.379 | +0.140 | 0.088 ± 0.005 | 0.542 | 0.266 | 0.520 | 0.529 | 0.465 | 0.693 | 0.614 | 0.558 ± 0.009 | 2.7 |
| Sonata (108M) | **0.576 ± 0.014** | 0.417 | +0.159 | **0.134 ± 0.014** | 0.572 | 0.304 | 0.559 | 0.574 | 0.512 | 0.762 | 0.623 | 0.607 ± 0.014 | 10.0 |

Per seed (666 / 1234 / 2024): Utonia-tiny 0.628 / 0.550 / 0.553; Utonia-small 0.582 / 0.563 / 0.562;
PTv3-nuScenes 0.561 / 0.544 / 0.526; LitePT-S 0.515 / 0.515 / 0.528; Sonata 0.589 / 0.578 / 0.560.

- The recipe helps every encoder on every seed (+0.11 to +0.16 on average).
- Utonia-tiny and Utonia-small are tied: tiny leads only through seed 666 (+0.046), small is ahead on
  the other two (0.013 and 0.009).
- Both Utonias beat PTv3-nuScenes on all 3 seeds, but by little (small +0.019 to +0.036, tiny +0.006 to
  +0.067). Without augmentation these three were tied.
- LitePT-S stays last (level with PTv3-nuScenes on seed 2024 only).
- Sonata ties with both Utonias at AP3D@0.35 and SDS (vs Utonia-small per seed: +0.007 / +0.015 / -0.002),
  but is better at AP3D@0.50 on all 3 seeds (0.126 / 0.151 / 0.126 vs 0.116 / 0.106 / 0.106). It costs
  2.8x the training time and 3x the parameters, so Utonia-small stays the suggested encoder.

### 6D rotation head (2026-12-20, queue_rot6d.sh, all 6 runs done) and posture balancing (queue_bal.sh)

RESULT, 3 seeds each (cut-off 0.3, epochs 6-12), against the same encoder with the yaw-only head:

| encoder | head | AP3D@0.35 | AP3D@0.50 | SDS | near | off | cut 0.1 |
|---|---|---|---|---|---|---|---|
| Utonia-small | yaw-only | **0.569+-0.011** | 0.109+-0.006 | **0.568** | 0.313 | | 0.590 |
| Utonia-small | 6D rotation | 0.460+-0.008 | 0.116+-0.005 | 0.561+-0.006 | 0.150 | 0.348 | 0.476+-0.007 |
| Utonia-tiny | yaw-only | **0.577+-0.044** | 0.114+-0.015 | **0.572** | 0.349 | | 0.600 |
| Utonia-tiny | 6D rotation | 0.467+-0.014 | 0.120+-0.004 | 0.566+-0.001 | 0.163 | 0.362 | 0.486+-0.014 |
| Utonia-small | 6D + posture balance (s666 only) | 0.410 | 0.102 | 0.536 | 0.080 | 0.286 | 0.428 |

Per seed 666 / 1234 / 2024: small 6D 0.464 / 0.452 / 0.465; tiny 6D 0.452 / 0.475 / 0.476.
The 6D head loses ~0.11 AP3D@0.35 on both encoders and every seed; AP3D@0.50 is slightly higher
(+0.006, within noise). Posture balancing made it worse on every posture (see below). Yaw-only stays.

First run in detail (seed 666):

Utonia-small, augmentation + EMA, seed 666, cut-off 0.3; only the box the head predicts differs.

| head | AP3D@0.35 | AP3D@0.50 | SDS | near | far | centre | off | recall | precision | cut 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|
| yaw-only (seed 666) | 0.582 | 0.116 | 0.574 | 0.288 | | | 0.540 | | | 0.600 |
| 6D rotation (seed 666) | 0.464 | 0.118 | 0.559 | 0.163 | 0.481 | 0.596 | 0.345 | 0.679 | 0.555 | 0.480 |

- Worse at AP3D@0.35 (-0.118, about 10x the yaw-only seed std), equal at AP3D@0.50, slightly lower SDS. Losses
  are largest near the sonar and off the beam axis. Cause not known yet.
- Not explained by the tilted box being tighter: on 400 val divers with simulated centre (0-0.35 m), size
  (10%) and rotation (0-45 deg) errors, the tilted box passed IoU 0.35 more often than the yaw-only box at
  every error level (e.g. 0.25 m and 20 deg: 91% vs 75%). So the head must be making larger errors, or a bug
  remains.
- Error breakdown (official scorer, last evaluated epoch, cut-off 0.1; errors are means over 3D matches only):

  | head | AP3D@0.35 | APBEV@0.35 | ATE m | ASE | AOE3D deg | TILT deg |
  |---|---|---|---|---|---|---|
  | yaw-only | 0.590 | 0.795 | 0.200 | 0.457 | 54.3 | 25.6 |
  | 6D rotation | 0.472 | 0.799 | 0.185 | 0.335 | 49.0 | 32.7 |

  Divers are found equally well from above, position and size are better, but the predicted lean (TILT) is
  worse than simply assuming upright. So the rotation is the weak part. The sanity check memorised 105
  training frames to 2.0 deg (SDS 0.983, AP3D@0.35 0.99): the head can represent rotation; it does not generalise.
- Per posture (scripts/rotation_errors.py, epochs 6-12, cut-off 0.3, matched by BEV IoU >= 0.35; found 3D =
  share of all divers whose matched box has 3D IoU >= 0.35; lean = median angle from vertical):

  | posture | divers (7 epochs) | found BEV yaw / 6D | found 3D yaw / 6D | 6D with true rotation | true lean | 6D lean | 6D head/feet swapped |
  |---|---|---|---|---|---|---|---|
  | upright (< 30 deg) | 8267 | 0.92 / 0.91 | **0.83** / 0.64 | 0.68 | 0 | 34 | 28% |
  | tilted (30-60) | 2135 | 0.88 / 0.88 | 0.72 / **0.81** | 0.82 | 44 | 56 | 1% |
  | flat (>= 60) | 2751 | 0.84 / 0.85 | 0.62 / **0.68** | 0.70 | 80 | 81 | 3% |
  | all | 13153 | 0.90 / 0.89 | **0.77** / 0.67 | 0.70 | 12 | 47 | 19% |

  The 6D head beats yaw-only on tilted and flat divers; the whole loss is on upright ones, which it tips over.
  Giving its boxes the true rotation recovers little (0.64 -> 0.68), so for upright divers size or position is wrong
  too: it misreads the posture as a whole, not just the angle.
- Likely cause: posture differs between the splits. Upright: 23% of train divers, 63% of val; flat: 61% of train,
  21% of val (so val also flatters yaw-only). A lean of exactly 0 is labelled on 31% of val and 11% of train
  divers, mostly whole scenes (val 0048, 0000; train 0063, 0067). Photos of 18 such frames show divers really
  standing or kneeling, often beside a calibration board, so these are not label errors.
- RESULT of the fix below (2026-12-20, seed 666): balancing HURTS. AP3D@0.35 0.464 -> 0.410, SDS 0.559 -> 0.536,
  near 0.163 -> 0.080. Per posture (found 3D, unbalanced -> balanced): upright 0.64 -> 0.57, tilted 0.81 -> 0.74,
  flat 0.68 -> 0.65, all 0.67 -> 0.62. Upright divers are still tipped over (median predicted lean 34 -> 37 deg,
  head/feet swapped 28% -> 31%) with 33% upright training divers instead of 23%. So the train/val posture mix
  is NOT the main cause. Every posture got worse, probably because the few upright/tilted frames are repeated
  (~9,800 distinct frames per epoch instead of ~15,300). Cause of the upright failure still unknown.
  Untested idea: ez (feet -> head) is a plain L1 target; when head and feet are hard to tell apart on an
  upright diver the outputs may land between "up" and "down", and Gram-Schmidt turns that into a lean. A
  sign-free axis plus a separate head-up/down score would test it.
- RESULT, yaw-only head + balance (2026-12-20, seed 666): no gain. AP3D@0.35 0.582 -> 0.576, AP3D@0.50 0.116 -> 0.106,
  SDS 0.574 -> 0.570, near 0.288 -> 0.333, off 0.540 -> 0.512, cut 0.1 0.600 -> 0.601; recall 0.750, precision 0.614.
  Found 3D: upright 0.83 -> 0.82, tilted 0.72 -> 0.68, flat 0.62 -> 0.58, all 0.77 -> 0.75. The AP change is within
  seed noise (std 0.011), one seed only. Balancing is dropped for both heads; seeds 1234 / 2024 not run.
- Why does 6D help SonarVoxNet and not us? OPEN (2026-12-23). Paper (arXiv 2610.01644, Table III, test split, no
  augmentation, 2 seeds), only the head changes: sparse 0.319 -> 0.515 AP3D@0.35, 0.016 -> 0.233 AP3D@0.50; dense
  0.328 -> 0.538, 0.020 -> 0.187. Ours (val): 0.569 -> 0.460 and 0.109 -> 0.116.
  - Val is 63% upright, which favours yaw-only. But reweighting our "found 3D" shares to the train mix (23 / 16 / 61%)
    gives yaw 0.68, 6D 0.69: a tie. So posture mix explains the loss, not the missing gain.
  - Our 6D AP3D@0.50 is about half theirs, so our 6D setup itself is suspect (splits differ, so not proof).
  - Differences: they regress ex, ey (ez derived) without symmetry folding, we ez, ex with it; BEV backbone + 2D head
    vs our 3D head without one; LR 1e-3 for 20 epochs vs 2e-4 stopped at 12. None tested separately.
  - Update after reading APC_TDC's code (commit 7d444da): it regresses ez, ex with L1 and the same +-ex folding, exactly
    like ours, so the rotation target and loss are NOT the difference. Its single-frame model reports AOE3D 31.7 deg
    on val; ours is 49.0 (protocols may differ). APC publishes no yaw-only comparison. What differs: 2D U-Net
    with height folded in, 24 epochs of cosine at LR 1e-3, posture-balanced copy-paste, pitch / roll +-3 deg.
  - The head's small reach does not fit the failure: its convs cover 85% of an upright val diver's points, 68% of a
    tilted one's and 51% of a flat one's (medians), yet only upright divers get worse.
  - RESULT, scripts/check_train_frames.sh (2026-12-23, seed 666, epoch 12, every 10th train frame without
    augmentation vs val; the train frames were trained on). The 6D head is NOT broken, it OVERFITS:

    | found 3D (train / val) | upright | tilted | flat | all |
    |---|---|---|---|---|
    | yaw-only | 0.92 / 0.82 | 0.66 / 0.73 | 0.93 / 0.62 | 0.89 / 0.76 |
    | 6D | 0.97 / 0.63 | 0.99 / 0.82 | 0.99 / 0.65 | 0.99 / 0.66 |

    6D upright: predicted lean 1 deg on train, 34 on val; body-axis error 2 vs 29 deg; head/feet swapped 0% vs 33%.
    On train 6D beats yaw-only on every posture. Labels, augmentation, loss, decoding and capacity are fine.
  - Likely reason upright fails most: 4 of 19 train scenes (0063, 0091, 0065, 0067) hold 73% of the 4573 upright
    train divers, so there are few different examples. This also fits why BALANCE_POSTURE failed: it repeats them.
  - READY (2026-12-23): scripts/queue_paste.sh, DATA_CONFIG.COPY_PASTE (copy_paste.py, adapted from APC_TDC), seed 666:
    Utonia-small with the 6D head (compare 0.464) and with the yaw-only head (compare 0.582). Each training frame
    is filled up to a random 1-4 divers cut from other training frames, postures equally often, new bearing and
    range, shadow removed; then pitch / roll up to +-3 deg on half of the frames. Two side effects to remember:
    empty frames (~26%) now get divers, so they are trained on, and frames hold more divers than in val.
    Tested locally on real frames: old configs give identical samples; val untouched; 273 of 273 pasted bodies match
    their source; labelled divers keep 99% of their points (worst 81%); postures 33 / 35 / 32%; both heads'
    losses compute.
  - RESULT of copy-paste, 3 seeds (2026-12-25): Utonia-small + 6D head + copy-paste is the BEST MODEL SO FAR and the
    sonar model proposed for fusion. AP3D@0.35 per seed 666 / 1234 / 2024: 0.649 / 0.642 / 0.659.

    | Utonia-small, aug + EMA, 3 seeds | AP3D@0.35 | AP3D@0.50 | SDS | near | off | cut 0.1 |
    |---|---|---|---|---|---|---|
    | 6D, no copy-paste | 0.460+-0.008 | 0.116+-0.005 | 0.561+-0.006 | 0.150 | 0.348 | 0.476+-0.007 |
    | 6D + copy-paste | **0.650+-0.009** | **0.223+-0.006** | **0.666+-0.003** | 0.305 | 0.599 | 0.679+-0.009 |

    Every 6D + copy-paste seed beats the yaw-only mean (0.569+-0.011). Also: far 0.665, centre 0.613, recall 0.796,
    precision 0.647. Found 3D per seed: upright 0.82 / 0.81 / 0.84, tilted 0.77 / 0.79 / 0.77, flat 0.71 / 0.71 / 0.70,
    all 0.79 / 0.79 / 0.80; head/feet swapped 2% on all seeds. Tilted is slightly below 6D without copy-paste (0.81, s666).
    The encoder ranking was measured with the yaw-only head without copy-paste and is not rechecked with this recipe.
  - Train frames against val (2027-01-01, 6D + copy-paste, seed 666, epoch 12, every 10th train frame, no augmentation):

    | split | found BEV | found 3D | upright | tilted | flat | axis error deg |
    |---|---|---|---|---|---|---|
    | train | 0.99 | 0.98 | 0.96 | 0.99 | 0.98 | 6 |
    | val | 0.85 | 0.75 | 0.76 | 0.76 | 0.69 | 12 |

    On these train frames AP3D@0.35 is 0.941 and SDS 0.892 (cut-off 0.1). So copy-paste helps val a lot, but the model still
    nearly memorises its training frames. For fusion this matters: proposals on train are almost always right, so a
    second stage trained on them would learn to trust sonar and ignore the photo. It needs proposals from models that did
    not train on those scenes.
  - Seed 666 in detail (2026-12-23), both heads. Better with the 6D head, worse with the yaw-only head:

    | head | copy-paste | AP3D@0.35 | AP3D@0.50 | SDS | near | far | centre | off | recall | precision | cut 0.1 |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 6D | no | 0.464 | 0.118 | 0.559 | 0.163 | 0.481 | 0.596 | 0.345 | 0.679 | 0.555 | 0.480 |
    | 6D | yes | **0.649** | **0.223** | **0.663** | 0.328 | 0.669 | 0.621 | 0.592 | 0.790 | 0.651 | 0.679 |
    | yaw-only | no | 0.582 | 0.116 | 0.574 | 0.288 | | | 0.540 | | | 0.600 |
    | yaw-only | yes | 0.511 | 0.115 | 0.537 | 0.273 | 0.515 | 0.506 | 0.456 | 0.741 | 0.571 | 0.536 |

    6D +0.185 AP3D@0.35, and +0.067 over the best yaw-only run on this seed. Yaw-only -0.071; found 3D without -> with:
    upright 0.83 -> 0.81, tilted 0.72 -> 0.63, flat 0.62 -> 0.62, all 0.77 -> 0.74; cause not tested. The run changes
    several things at once (pasting, equal postures, empty frames used, small tilts), so the gain cannot be
    credited to one of them. 6D per posture, without -> with copy-paste (epochs 6-12, cut-off 0.3):

    | posture | found BEV | found 3D | predicted lean (true) | axis error deg | head/feet swapped |
    |---|---|---|---|---|---|
    | upright | 0.91 -> 0.89 | 0.64 -> **0.82** | 34 -> 4 (0) | 29 -> 7 | 28% -> 3% |
    | tilted | 0.88 -> 0.84 | 0.81 -> 0.77 | 56 -> 45 (44) | 25 -> 18 | 1% -> 0% |
    | flat | 0.85 -> 0.88 | 0.68 -> 0.71 | 81 -> 83 (80) | 15 -> 15 | 3% -> 3% |
    | all | 0.89 -> 0.88 | 0.67 -> **0.79** | 47 -> 18 (12) | 23 -> 11 | 19% -> 2% |

    The upright failure is fixed (yaw-only without copy-paste: 0.83 upright, 0.77 all). True rotation would add only
    0.01 (0.79 -> 0.80), so rotation no longer limits found 3D; the gap to found BEV (0.88) is height, size or position.
    Upright chest direction is still poor (median error 41 deg).
    "Yaw-only stays" above is superseded by the 3-seed result. No more yaw-only copy-paste seeds.
  - The paper does not say how its yaw-only labels were made. Best score a perfect yaw-only box can reach on val (share
    with IoU >= 0.35 / 0.50): enclosing box (ours) 0.96 / 0.76, tilt simply dropped 0.91 / 0.76; on train
    0.94 / 0.69 and 0.71 / 0.43.
- RESULT of snap_upright.py (2026-12-20, 6 runs x epochs 6-12, cut-off 0.3), mean of 3 seeds:

  | snap boxes leaning less than | small AP3D@0.35 | small SDS | small TILT deg | tiny AP3D@0.35 | tiny SDS | tiny TILT deg |
  |---|---|---|---|---|---|---|
  | none (as predicted) | 0.460 | 0.561 | 27.9 | 0.467 | 0.566 | 25.8 |
  | 30 deg | 0.460 | 0.562 | 26.4 | 0.466 | 0.566 | 24.3 |
  | 50 deg | 0.459 | 0.569 | 20.3 | 0.465 | 0.569 | 20.4 |
  | 90 deg (all upright) | 0.329 | 0.499 | 20.1 | 0.322 | 0.493 | 19.9 |

  Snapping fixes the lean (TILT 28 -> 20 deg, SDS +0.008) but AP3D@0.35 does not move on any seed. So the wrong
  lean is NOT what loses the detections (agrees with "+true rot" 0.64 -> 0.68 above): the 6D head's upright
  boxes are also wrong in size or position. Making every box upright costs 0.13: its sizes only fit its own
  rotation. No cheap post-processing fix; yaw-only stays.
- Test (2026-12-20, no training): scripts/snap_upright.py rescores the saved 6D predictions with every box
  leaning less than 20 / 30 / 40 / 50 / 90 deg made exactly upright (chest direction, centre, size kept). If
  AP3D@0.35 rises to ~0.57 the upright guess is the whole problem. Checked on synthetic predictions (true val
  boxes, upright ones tipped 35 deg, a third also head/feet swapped): snapping at 40 deg brings TILT 45 -> 10 deg
  and SDS 0.917 -> 0.981; untouched boxes stay at AP 1.0; snapping everything (90) costs flat divers (AP 0.90).
- Fix tested (2026-12-20): scripts/queue_bal.sh, DATA_CONFIG.BALANCE_POSTURE, seed 666, ~7 h: Utonia-small with
  the 6D head and with the yaw-only head, each against its unbalanced run. Training frames are drawn at random
  so upright / tilted / flat divers get equal shares (equal, not val's mix); epoch length unchanged.
  Checked locally on the real labels: shares 23.5 / 15.5 / 61.0 -> 33 / 33 / 33 %, no empty frames, a new
  draw every epoch, ~9,800 distinct frames per epoch and 15,300 of 15,305 over 12 epochs, most repeated frame
  3.4x per epoch; val and existing configs unchanged. Not tested: a real GPU run. If it helps: SEEDS="1234 2024".
  Small tilt augmentation as APC does is the next idea after this.

### Sonar + camera fusion, box matching, first runs (2027-01-02, branch exp/fusion, docs/FUSION.md there), seed 666

Research only: the challenge forbids the camera images. Ready-made sonar boxes, frozen DINOv3 ViT-S/16, one
cross-attention layer, 6 epochs, LR 5e-4 (not tuned). Same every-4th-frame val as everywhere.

Boxes from the three held-out sonar models: train AP3D@0.35 0.723, AP3D@0.50 0.385, SDS 0.715 (4202 of 4859 divers
found), so train is now close to val at 0.35 (it was 0.941), still easier at 0.50.

| epoch | no photo: SDS | AP3D@0.35 | AP3D@0.50 | photo: SDS | AP3D@0.35 | AP3D@0.50 |
|---|---|---|---|---|---|---|
| sonar boxes, unchanged | 0.669 | 0.654 | 0.225 | 0.669 | 0.654 | 0.225 |
| 1 | 0.669 | 0.696 | 0.176 | **0.682** | 0.713 | **0.232** |
| 2 | 0.673 | 0.706 | 0.200 | 0.681 | **0.729** | 0.215 |
| 3 | **0.674** | **0.706** | **0.220** | 0.665 | 0.683 | 0.201 |
| 4 | 0.640 | 0.652 | 0.161 | 0.637 | 0.632 | 0.185 |
| 5 | 0.615 | 0.594 | 0.133 | 0.598 | 0.557 | 0.160 |
| 6 | 0.601 | 0.566 | 0.121 | 0.577 | 0.504 | 0.145 |

- No proof yet that the photo helps. Best epoch against best epoch: +0.008 SDS, +0.023 AP3D@0.35, but one seed, and the
  epoch was picked on val. From epoch 3 on the photo version has the lower SDS and AP3D@0.35.
- Both versions end below the unchanged sonar boxes: the second stage gets worse on val the longer it trains,
  also without a photo. Looks like overfitting to the 21 train scenes; the cause is not tested. One suspect: the query
  holds the absolute position of the box.
- Most of the AP3D@0.35 gain over the sonar boxes (+0.05 of +0.075) also comes without a photo.
- Far below the target (top 2 of the challenge: SDS 0.760 / 0.746, on test, so not directly comparable).

### Sanity checks (memorise 105 training frames, pass = APBEV@0.35 >= 0.8)

All pipeline 2 configs pass, including Sonata after the fused-attention fix (0.99). Utonia-small fails at
LR 1e-3 (0.11) and passes at LR 2e-4 (0.99). The Utonia-small LR 2e-4 sanity run also showed tilt
error ~62 deg with near-perfect centres: the expected cost of yaw-only boxes.

## Findings so far

1. Pipeline 2 with a pretrained encoder (0.42-0.43, 3 seeds) beats the best pipeline 1 model (0.349).
2. Self-supervised Utonia pretraining adds ~+0.11 on all 6 paired seeds; PTv3-nuScenes adds +0.04 on
   average (not significant with 3 seeds, none at AP3D@0.50).
3. The three best pretrained models are tied; Utonia-small (37M) is not better than Utonia-tiny (9.3M).
4. From scratch, PTv3-nuScenes (5 cm tokens, 46M) is strong (0.390); Utonia from scratch is weak
   (0.31-0.33). Our small PTv3 on 0.1x0.1x0.5 m voxels scores 0.235 (token size, model size and input
   scaling all differ; not separated yet).
5. LR 2e-4 helps LitePT (0.262 -> 0.341 from scratch) but not our small voxel encoders
   (PTv3 / hybrid RoPE unchanged, sparse conv worse).
6. In pipeline 2, global attention on top of sparse conv helps (0.236 vs 0.120 at 2e-4, 0.233 vs 0.177
   at 1e-3, one seed each). In pipeline 1 it did not (0.310 vs 0.315).
7. DSVT's nuScenes weights do not transfer (its pillar position encoding does not fit our 3D voxels).
8. AP3D@0.50 is low everywhere (best 0.072): box tightness is the main weakness.
9. Hybrid RoPE is a small single-scale relative of LitePT (conv, then attention with RoPE); hybrid CPE of
   PTv3. Their pretrained "big versions" are LitePT and PTv3-nuScenes.
10. Without pretraining, pipeline 2 is worse than pipeline 1 for every encoder (pipeline 1, 3 seeds vs
    pipeline 2, 1 seed): Dense Run A layers 0.349 vs 0.195, sparse conv 0.315 vs 0.177, hybrid RoPE 0.310 vs
    0.233, PTv3 0.290 vs 0.236, DSVT 0.289 vs 0.140, dense conv mixer 0.284 vs 0.219, SST 0.159 vs 0.099.
    So the 3D-head pipeline wins only with pretraining; pipeline 1 has never been tried pretrained.

## Pretrained checkpoints found (search of 2026-12-14)

Used: LitePT-S nuScenes, PTv3-nuScenes, Sonata, Utonia tiny / small, DSVT-nuScenes
(`scripts/get_pretrained.sh`).

Not used yet, transformers / point networks: Concerto (Pointcept, Hugging Face, not checked),
ScaLR / WaffleIron (valeoai/ScaLR, Apache, multi-LiDAR distilled from DINOv2), Utonia-base (137M).

Not used yet, sparse CNNs (download confirmed): MMDetection3D MinkUNet18/34 (SemanticKITTI; spconv,
torchsparse and Minkowski versions), SPVCNN, Cylinder3D, CenterPoint nuScenes; OpenPCDet CenterPoint
nuScenes (voxel 0.1 / 0.075, VoxelResBackBone8x), VoxelNeXt, SECOND, Voxel R-CNN, PV-RCNN, PointPillars;
self-supervised ALSO, BEVContrast, SLidR (Apache, SR-UNet / VoxelNet on nuScenes, SemanticKITTI), TARL,
SegContrast (MIT, MinkUNet), BEV-MAE (Waymo, academic only), AD-PT (ONCE), PonderV2 and MSC (indoor
SpUNet). Listed but no weights: Pointcept SpUNet / OA-CNNs / SPVCNN on outdoor data, Occupancy-MAE,
SPOT, Seal, SCPNet.

Dense: no dense 3D CNN pretrained on LiDAR or point clouds exists. LMSCNet (LiDAR scene completion) is
a 2D CNN with height as channels. Dense 3D CNN weights exist only for medical volumes (STU-Net,
MedicalNet, nnFoundationCNN, OpenMind ResEnc-L, Models Genesis) and video (torchvision r3d / mc3 /
r2plus1d, PyTorchVideo X3D / I3D / SlowFast); judged not worth it (domain too far from sparse sonar).

## Decisions and engineering notes

- Empty frames (~27% of Diver3D, no diver) are skipped in training by OpenPCDet (`dataset.py`: a
  training frame with no gt box is replaced by a random other frame). True for every run so far, both
  pipelines. Validation keeps them, so any detection there is a false alarm; precision is ~0.43-0.58 for
  all models. Measured 2026-12-15 (`failure_stats.py`, epochs 6-12, seeds pooled; ~26% of val frames are empty):

  | model | empty frames with a detection | FA per empty frame | FA per diver frame | share of FA on empty frames |
  |---|---|---|---|---|
  | PTv3-nuScenes pre | 0.620 | 0.710 | 0.385 | 0.393 |
  | Utonia-tiny pre | 0.548 | 0.641 | 0.369 | 0.379 |
  | Utonia-small pre | 0.521 | 0.596 | 0.349 | 0.375 |
  | LitePT pre (LR 2e-4) | 0.535 | 0.632 | 0.418 | 0.347 |
  | Sonata pre | 0.422 | 0.481 | 0.337 | 0.333 |
  | PTv3-nuScenes scratch | 0.501 | 0.572 | 0.383 | 0.344 |
  | Utonia-tiny scratch | 0.353 | 0.388 | 0.345 | 0.284 |
  | Utonia-small scratch | 0.351 | 0.383 | 0.321 | 0.296 |

  Pretrained models put ~1.7x more false alarms on an empty frame than on a diver frame, and fire on more
  than half of all empty frames; pretraining raises false alarms on empty frames (Utonia-tiny 0.39 -> 0.64
  per frame) while those on diver frames stay about the same. So keeping empty frames in training is worth
  testing.
- Pipeline 2 pretrained runs use LR 2e-4 (LitePT: 0.289 at 1e-3 vs 0.402 at 2e-4).
- PTv3 and Sonata use torch's fused scaled_dot_product_attention (flag `USE_SDPA`), same result to 1e-7;
  without it Sonata ran out of memory on the 16 GB GPU.
- Checkpoints: only the newest keeps the optimizer state (`ckpt_slim.py`, setup patch [3f]); queues keep
  only the final checkpoint (`KEEP_CKPTS=last`). From 2026-12-15 a finished run also loses the optimizer state of its last
  checkpoint (`train.sh` runs `ckpt_slim.py --all`; finished runs are never resumed). Epoch-10 checkpoints were deleted on 2026-12-14 to free
  disk, so the attention-removed test (`attn_off_test.sh`) can only use epoch 12 for older runs.
- Queues stop before a run if the disk has < 5 GB free. The lab disk is ~295 GB and nearly full;
  ~230 GB is used outside the home folder (not investigated).
- Utonia-tiny is the preferred base model if it ties with PTv3-nuScenes after augmentation (5x smaller).

## Open plans

Direction (student, 2026-12-15): pipeline 2 only, pretrained encoders only, no more from-scratch runs.
Take the pipeline 1 models that did well and try their pretrained counterparts in pipeline 2:
Dense / sparse Run A -> MinkUNet34 (SemanticKITTI); hybrid RoPE -> LitePT; hybrid CPE / PTv3 ->
PTv3-nuScenes (done) and Concerto. DSVT (did not transfer), FSHNet, SST: skipped.

1. Proposed next, in order: MinkUNet34 pretrained (3 seeds); LitePT pretrained seeds 1234, 2024.
   Concerto later, one seed first: SOTA on indoor benchmarks (NeurIPS 2025, ScanNet 80.7 mIoU fine-tuned),
   no published outdoor results, PTv3-base size (~108M, ~10 h per run like Sonata), older than Utonia.
2. Later pretrained options: CenterPoint-nuScenes encoder (needs a new upsampling decoder),
   BEVContrast / ALSO SR-UNet (MinkowskiEngine format, needs conversion), ScaLR / WaffleIron.
2b. Empty frames: measured (many false alarms on empty frames, see notes). Test ready: setup patch [3g]
   adds DATA_CONFIG.KEEP_EMPTY_FRAMES; configs h3d_utonia_tiny_pre_lr2e-4_empty and
   h3d_ptv3nus_pre_lr2e-4_empty, seed 666 (~3 h + ~4 h), to compare with 0.411 and 0.450 (same seed).
2c. Protocol review (2026-12-15, outside review checked against the code). All runs share one protocol,
   so rankings stand and nothing is retrained; these only lower absolute numbers:
   RESULT (2026-12-16, see Protocol tests): 20 epochs hurt (stop at 12 stays); empty frames -0.037 at
   cut-off 0.3 (not adopted yet); cut-off 0.1 adds +0.04 to +0.07 on every model (adopt for new runs,
   computing the 0.3 numbers from the same predictions so old and new stay comparable).
   - Stop at epoch 12 of a 20-epoch one-cycle (PCT_START 0.4): epochs 6-12 run at ~75-100% of peak LR,
     no model gets the low-LR end. Test: Utonia-tiny pre seed 666 to epoch 20, with and without empty
     frames (tags runQ_s666 / runP_s666). Report keeps 6-12; `report.py --epochs 16-20` for the end.
   - Score cut-off 0.3 (SonarVoxNet protocol, also used for pipeline 1) lowers AP. Cheap check, no
     training: `bash scripts/rescore_threshold.sh 0.1 12` on the kept epoch-12 checkpoints.
   - Yaw-only ceiling measured: perfect yaw boxes score AP3D@0.35 0.94 / @0.50 0.66 (best model 0.43 / 0.07),
     so the yaw-only target is reachable in principle. But the ceiling only says the target can be
     scored, not that it is easy to learn: an enclosing yaw box changes size as the diver tilts, so the
     size targets are noisy. The SonarVoxNet paper's SO(3) head adds ~0.33 on the same backbone, and
     APC_TDC (test AP3D@0.35 0.80) uses a 6D rotation head. So the rotation head moves up: right after
     the augmentation test, not last. APC also has every item in this list fixed (24 epochs to the
     end of a cosine schedule, AdamW + EMA, beam-space copy-paste + mirror + small rotations, top-100
     with no score cut-off, 6 features per voxel, 0.25 m z cells), plus a 5-frame model, ensemble,
     tracking and point-count rescoring (its 0.80 is the full system on test, not a single model).
   - Minor / unchecked: 0.5 m head cells in z; intensity fed in [0, 1] where Pointcept uses [-1, 1].
3. Data augmentation on Utonia-tiny (1 seed), then a 6D rotation head (APC / SonarVoxNet style), then the top 3 x 3 seeds with both.
   READY (2026-12-16): scripts/queue_aug.sh, Utonia-tiny pre seed 666, stop at 12, 4 runs (~13 h):
   _aug (y-mirror, yaw +-5 deg, height shift std 0.15 m), _aug_ema (+ weight EMA 0.999), _ema, _cut01
   (baseline). New pieces: setup patch [3h] (OPTIMIZATION.EMA_DECAY; checkpoints hold the EMA weights,
   raw weights in model_state_raw for resuming; ckpt_slim drops them) and evaluation at score cut-off
   0.1: report.py filters such runs to > 0.3 for the main columns (identical to what the head outputs
   at 0.3) and adds a 'cut 0.1' column. failure_stats.py / eval_by_range.py still score whatever is
   in the file, so for 0.1 runs their false-alarm counts are not comparable with older runs.
   Tested locally: EMA update / save / resume / slim on a toy model; the augmentations keep every
   diver's points inside its box on 20 real frames; the 0.3 filter equals a filtered file exactly.
   Not tested: a real GPU run.
   RESULT (2026-12-16): all 4 runs finished (~12 h). Augmentation + EMA 0.628 vs 0.411 (+0.217), see
   "Augmentation and weight EMA". Both adopted. Next: seeds 1234 / 2024 of _aug_ema, then every
   encoder with augmentation + EMA, then the 6D rotation head.
   READY (2026-12-16): scripts/queue_aug_all.sh, 14 runs (~70 h): Utonia-tiny s1234 / s2024, then seed 666
   of Utonia-small / PTv3-nuScenes / LitePT-S, then their seeds 1234 / 2024, then Sonata x 3 (last, can be
   stopped). New configs h3d_{utonia_small,ptv3nus,litept,sonata}_pre_lr2e-4_aug_ema.yaml = the base config
   plus exactly the Utonia-tiny _aug_ema additions (generated, and checked to reproduce that config).
   6D ROTATION HEAD READY (2026-12-18): scripts/queue_rot6d.sh, sanity check + Utonia-small x 3 + Utonia-tiny
   x 3 (~20 h), each against its _aug_ema run. DENSE_HEAD.SO3 + DATA_CONFIG.SO3_BOXES: the head predicts
   log (l, w, h) and ez, ex (6 numbers, Gram-Schmidt) of the real tilted box; heatmap, centre and NMS are
   unchanged. Tested locally on CPU with OpenPCDet's own code: yaw-only path bit-identical to before;
   mirror / rotation / shift keep every body-frame point to 0.003 mm on 47 real frames; a perfect
   prediction scores SDS / AP3D 1.000 in the official scorer on 168 val frames. Not tested: a real GPU run.
   Ceiling of yaw-only boxes on those 168 frames: SDS 0.770, AP3D@0.35 0.916, AP3D@0.50 0.659.
   Meeting (supervisor): first pick the encoder, then fuse it with DINOv3 (propose ideas, no training yet);
   augmentation and the rotation head matter later. The challenge ranks by SDS.
   Fusion is a two-person project: this repo is the sonar branch; a teammate has the camera images and does
   the DINOv3 branch. To agree with her: frame matching and calibration. Diver3D itself has no images; they are in uScenes (arXiv 2608.27795), whose
   GitHub repository was empty on 2026-12-18, and the paper calls the sonar-camera pairs "temporally
   synchronized but not spatially registered" (no reliable extrinsic calibration yet).
4. A pipeline 2 report in the same format as the pipeline 1 PDF (curves, per-seed tables, conclusions).
