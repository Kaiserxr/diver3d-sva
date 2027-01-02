# Sonar model with earlier frames (2027-01-02)

**Status: code and checks only, no score yet.** Goal: beat the val bar of docs/FUSION.md (SDS 0.727 / 0.737, all val frames) together with the photo stage.

Utonia still sees only the current frame. Next to it, a small 3D U-Net (1.1 M weights, from scratch) reads the raw cells of the current and the 4 earlier frames,
and its 64 channels are put beside Utonia's 128 in front of the head. Only earlier frames, never later ones.

Why it may help:
- Measured on 500 train frames: of the cells with diver points, 81% were also filled 1 frame earlier and 55% 4 frames earlier; for all other points 58% and 36%.
  So persistence tells divers from clutter. At 32 frames back the difference is almost gone (23% / 16%), so a long background map is not worth it.
- Utonia's features are max-pooled per head cell, which loses how many points there were. Point counts alone raised our val SDS from 0.663 to 0.689.
- APC_TDC's 5-frame model beats its 1-frame model by 0.078 SDS on test (raw). It also uses 2 later frames, and it has no pretrained encoder, so our gain may differ.

Copy-paste also pastes the diver into the earlier frames, with its own real motion.
`h3d_utonia_small_hist0` is the control: same side branch, current frame only. Run: `bash scripts/queue_history.sh`.
