#!/usr/bin/env bash
# The best sonar recipe + 4 EARLIER frames in a side branch (docs/HISTORY.md). One seed at a time:
#   1. check_history.py on the GPU with the real Utonia: must pass
#   2. training, 12 of 20 epochs as every run so far
#   3. its boxes for all val frames, then scores with and without past_frames.py, next to the old sonar model
#
#   bash scripts/queue_history.sh                     # h3d_utonia_small_hist4, seed 666
#   CFG=h3d_utonia_small_hist0 SEED=1234 bash scripts/queue_history.sh
# Interrupted? Run the same command again.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
REPO="$PWD"; mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="${CFG:-h3d_utonia_small_hist4}"; SEED="${SEED:-666}"; TAG="runP_s$SEED"
DATA="$REPO/third_party/OpenPCDet/data"; OUT="$REPO/third_party/OpenPCDet/output"; RUN="$OUT/diver3d_models/$C/$TAG"
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
stop() { say "STOP: $*"; exit 1; }
pgrep -f 'python (train|test)\.py' > /dev/null && stop "another run is using the GPU"
(( $(df -Pk . | awk 'NR==2{print int($4/1048576)}') >= 3 )) || stop "less than 3 GB free"       # peak ~2.3 GB: 12 slim checkpoints + 1 full

if [[ ! -f "$RUN/FINISHED" ]]; then
    say "checks, $C"
    (cd third_party/OpenPCDet/tools && python ../../../scripts/check_history.py --cfg "cfgs/diver3d_models/$C.yaml") || stop "check_history.py failed"
fi
say "training $C $TAG"
PCDET_STOP_EPOCH=12 RESUME=1 SEED="$SEED" KEEP_CKPTS="last" bash scripts/train.sh "$C" "$TAG" --num_epochs_to_eval 14 --wo_gpu_stat \
    > "logs/history__${C}__$TAG.log" 2>&1 || { tail -25 "logs/history__${C}__$TAG.log"; stop "training failed"; }
say "scores per epoch (every 4th val frame, cut-off 0.1)"
grep -hE '^ +(SDS|AP3D@0.35|AP3D@0.50) ' "logs/history__${C}__$TAG.log" | paste - - - | tail -7

FILE="$RUN/eval/epoch_12/val/fusion_val/final_result/data/diver3d_val_pred.json"
if [[ ! -f "$FILE.ok" ]]; then
    (cd third_party/OpenPCDet/tools && python test.py --cfg_file "cfgs/diver3d_models/$C.yaml" --extra_tag "$TAG" --ckpt "$RUN/ckpt/checkpoint_epoch_12.pth" \
        --eval_tag fusion_val --workers 8 --set DATA_CONFIG.SUBSAMPLE.test 1 MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH 0.05) \
        > "logs/history__boxes__${C}__$TAG.log" 2>&1 || { tail -25 "logs/history__boxes__${C}__$TAG.log"; stop "test.py failed"; }
    touch "$FILE.ok"
fi
# the numbers chosen on the held-out train boxes of the old sonar model are reused: nothing is chosen on val
python scripts/past_frames.py --data "$DATA/diver3d" --train "$DATA/fusion_boxes/train.json" --out "$OUT/fusion2_s666" old_sonar="$DATA/fusion_boxes/val.json" "${C#h3d_utonia_small_}_s$SEED=$FILE" || stop "past_frames.py failed"
say "ALL DONE"
