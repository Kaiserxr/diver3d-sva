#!/usr/bin/env bash
# Does the 6D head also tip over upright divers it was TRAINED on? (GPU, inference only, a few minutes)
#
#   bash scripts/check_train_frames.sh            # Utonia-small seed 666, epoch 12: yaw-only and 6D head
#   bash scripts/check_train_frames.sh runP_s1234
#
# Scores the saved checkpoints on every 10th TRAIN frame (no augmentation), then prints the posture table
# of rotation_errors.py for train and for val at the same epoch. How to read the upright row of the 6D run:
#   still tipped over on train   the model never learned it: training schedule, loss or head
#   right on train, wrong on val it learned it but does not generalise: augmentation / data
# Configs, checkpoints and existing results are not changed. Finished parts are skipped on a rerun.
set -uo pipefail
TAG="${1:-runP_s666}"; E=12
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO"
OUT="$REPO/third_party/OpenPCDet/output/diver3d_models"
YAW=h3d_utonia_small_pre_lr2e-4_aug_ema; ROT=${YAW}_rot6d
PRED="eval/epoch_{}/train/trainframes/final_result/data/diver3d_train_pred.json"
if pgrep -f 'python train\.py' > /dev/null; then echo "a training run is using the GPU; start this again when it is done"; exit 1; fi
mkdir -p logs
for c in "$YAW" "$ROT"; do
    [[ -s "$OUT/$c/$TAG/${PRED/\{\}/$E}" ]] && { echo "already done: $c"; continue; }
    ckpt="$OUT/$c/$TAG/ckpt/checkpoint_epoch_$E.pth"; log="logs/${c}__${TAG}__trainframes.log"
    [[ -f "$ckpt" ]] || { echo "missing checkpoint: $ckpt"; exit 1; }
    echo "running $c on train frames ..."
    (cd third_party/OpenPCDet/tools && python test.py --cfg_file "cfgs/diver3d_models/$c.yaml" --extra_tag "$TAG" \
        --ckpt "$ckpt" --eval_tag trainframes --workers 8 \
        --set DATA_CONFIG.DATA_SPLIT.test train DATA_CONFIG.SUBSAMPLE.test 10) > "$log" 2>&1 \
        || { echo "FAILED, see $log"; tail -5 "$log"; exit 1; }
done
python scripts/rotation_errors.py --runs "$YAW:$TAG" "$ROT:$TAG" --epochs $E --split train --pred-file "$PRED"
python scripts/rotation_errors.py --runs "$YAW:$TAG" "$ROT:$TAG" --epochs $E
