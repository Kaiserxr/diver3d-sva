# Sonar + camera fusion, first version (branch exp/fusion)

**Research only.** The MaCVi Diver3D challenge forbids the rig's camera images. Never submit a model from this branch there.

**Status: code and shape checks only. Nothing has been trained; there is no fusion score yet.**

## What it is
A second stage behind the finished sonar detector (Utonia-small + 6D head + copy-paste, frozen).

1. The sonar model proposes up to 50 boxes with scores. Each one becomes a query: its 128 numbers from the 3D grid, the box, the score.
2. The box is projected into the photo (after undoing the training augmentation) and widened by 60 px.
3. One cross-attention layer lets the query look at the frozen DINOv3 ViT-S/16 patches (1280 x 720 -> 80 x 45 = 3,600 patches x 384), mostly inside that window.
4. A gate decides how much photo to let in. It starts at 0.12 and is exactly 0 without a photo or outside its view.
5. A small head changes the score and corrects the box. It starts at zero, so an untrained fusion model returns the sonar boxes unchanged.

About 0.24 M weights are trained. Files: `overlay/pcdet/models/fusion/`, `overlay/pcdet/models/detectors/sonar_camera_fusion.py`,
`overlay/pcdet/datasets/diver3d/camera.py`, config `fusion_utonia_small_dinov3s.yaml`.

## Checked on a laptop CPU (2026-12-30, again 2027-01-01 with cal-v2)
`scripts/check_fusion.py` passes on real sonar frames, labels and photos: projection is the same before and after augmentation (24 frames), shapes,
untrained output = sonar output, only the fusion part trains, gradients reach every weight, loss falls on 2 memorised frames, no-photo output ignores the image,
empty frames work. **Two parts were stand-ins there:** the sonar encoder (needs CUDA) and the DINOv3 weights (random numbers in a small model of the same shape).
Run the check again on the lab PC with the real ones before any training.

## Before training on the lab PC
1. Photos (4.8 GB): put or link the folder that holds `Person1..4` at `third_party/OpenPCDet/data/uscenes_photos`. Never add them to git.
2. Calibration: put `extrinsics_uscenes_sessions_cal-v2.yaml` in `third_party/OpenPCDet/data/` (not in git). Then `pip install transformers`
3. DINOv3 ViT-S/16 weights: accept Meta's licence on Hugging Face yourself (`facebook/dinov3-vits16-pretrain-lvd1689m`), then save the folder as `pretrained/dinov3/vits16`.
4. `bash scripts/setup_openpcdet.sh`, then `python scripts/check_fusion.py` (options are at the top of the file).

## Train (after the design is agreed)
```
bash scripts/train.sh fusion_utonia_small_dinov3s runF_s666 --pretrained_model <full path to the runP_s666 checkpoint_epoch_12.pth>
```
Always train the control too, same budget, no photo: add `--set MODEL.FUSION.USE_PHOTO False` and use another tag.
Test-only controls: `DATA_CONFIG.CAMERA.MODE none` or `wrong`, `MODEL.FUSION.SHIFT_PX "[100, 0]"`.
Use the sonar checkpoint and the fusion run with the same seed. Batch size, learning rate and run time are untested guesses.

## Known weak points
- **Calibration is approximate.** Since 2027-01-01 we use the uScenes file `extrinsics_uscenes_sessions_cal-v2.yaml` (status "draft"): the physical camera offset plus
  one rotation per recording session. Median error of the projected diver centre: 51 px on train, 77 px on val (our old estimate: 53 / 88), larger under 2 m.
  The centre of the diver's photo box falls inside the projected box in 99.8% (train) and 98.3% (val) of 1,474 checked frames.
  Its rotations were fitted on Diver3D box pairs; the file does not say whether val and test scenes were left out. With the rotation fitted on train scenes only the val error is 74 px,
  so the effect on a val score should be small, but say it when reporting.
- In some frames the photo box and the sonar box belong to different divers (seen in val scene_0080), so a large error there is not the calibration.
- The sonar model is much better on its own training frames than on new ones, so its training proposals are too good. Fusion could learn to trust sonar always.
  Compare recall and scores on train and val before training; if they differ a lot, jitter the proposals or make them with a model that did not see those scenes.
- Copy-paste must stay off here: pasted divers are not in the photo.
- A diver that the sonar never proposes cannot be found by this design.
