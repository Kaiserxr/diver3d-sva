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

## Honest training boxes (2027-01-01)
The best sonar model finds 98% of the divers in its own training frames (right 3D box) but 75% in val, so a fusion stage trained on
its boxes would learn to ignore the photo. Instead the 21 train scenes are cut into groups A, B, C (`datasets/diver3d/proposals.py`). Three sonar models with the
same recipe are trained, each without one group, and write the boxes for the group they never saw. Val boxes come from the best sonar model. The
fusion stage reads these files and runs no sonar network, so the query is the box and its score only (features of different models do not mix).
```
tmux new -s folds
bash scripts/queue_folds.sh                    # 3 sonar trainings + boxes -> third_party/OpenPCDet/data/fusion_boxes/
cd third_party/OpenPCDet/tools && python ../../../scripts/check_fusion_boxes.py
```
The last lines of the queue score the boxes on train and val. Train should now look about as hard as val (was AP3D@0.35 0.94 against 0.65).

## Train
```
bash scripts/train.sh fusion_boxes_dinov3s photo_s666 --num_epochs_to_eval 6 --wo_gpu_stat
bash scripts/train.sh fusion_boxes_dinov3s nophoto_s666 --num_epochs_to_eval 6 --wo_gpu_stat --set MODEL.FUSION.USE_PHOTO False DATA_CONFIG.CAMERA.MODE none
```
The second one is the control: same boxes, same budget, no photo (37 k trainable weights against 222 k). The gain of the photo is the difference between the two.
Test-only controls: `DATA_CONFIG.CAMERA.MODE none` or `wrong`, `MODEL.FUSION.SHIFT_PX "[100, 0]"`. Batch size, learning rate and run time are untested guesses.
`fusion_utonia_small_dinov3s` is the older version with the live sonar network; do not train it on the train split, for the reason above.

## Known weak points
- **Calibration is approximate.** Since 2027-01-01 we use the uScenes file `extrinsics_uscenes_sessions_cal-v2.yaml` (status "draft"): the physical camera offset plus
  one rotation per recording session. Median error of the projected diver centre: 51 px on train, 77 px on val (our old estimate: 53 / 88), larger under 2 m.
  The centre of the diver's photo box falls inside the projected box in 99.8% (train) and 98.3% (val) of 1,474 checked frames.
  Its rotations were fitted on Diver3D box pairs; the file does not say whether val and test scenes were left out. With the rotation fitted on train scenes only the val error is 74 px,
  so the effect on a val score should be small, but say it when reporting.
- In some frames the photo box and the sonar box belong to different divers (seen in val scene_0080), so a large error there is not the calibration.
- Copy-paste must stay off here: pasted divers are not in the photo.
- A diver that the sonar never proposes cannot be found by this design.
