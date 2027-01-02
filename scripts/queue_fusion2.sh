#!/usr/bin/env bash
# Second round of box-matching fusion (docs/FUSION.md, "Second round"). Needs the boxes of queue_folds.sh.
#   1. sonar boxes + points + earlier frames, no training (CPU)
#   2. four short trainings: with / without photo, each correcting score + box or only the score
#   3. their boxes for ALL val frames (last epoch, not the best one on val), and the photo model with photos of another scene
#   4. one table of everything
#
#   tmux new -s fuse2
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_fusion2.sh
#
# Interrupted? Run the same command again: finished parts are skipped.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
REPO="$PWD"; mkdir -p logs
exec > >(tee -a "logs/queue_fusion2__$(date +%Y%m%d-%H%M%S).log") 2>&1
C=fusion_boxes_dinov3s_v2; SEED="${SEED:-666}"; EPOCH=3
DATA="$REPO/third_party/OpenPCDet/data"; RUNS="$REPO/third_party/OpenPCDet/output/diver3d_models/$C"; TABLE="$REPO/third_party/OpenPCDet/output/fusion2_s$SEED"

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
stop() { say "STOP: $*"; exit 1; }
[[ -s "$DATA/fusion_boxes/train.json" && -s "$DATA/fusion_boxes/val.json" ]] || stop "no boxes: run scripts/queue_folds.sh first"
[[ -e "third_party/OpenPCDet/tools/cfgs/diver3d_models/$C.yaml" ]] || stop "config not linked: run scripts/setup_openpcdet.sh first"
pgrep -f 'python (train|test)\.py' > /dev/null && stop "another run is using the GPU; start this again when it is done"
(( $(df -Pk . | awk 'NR==2{print int($4/1048576)}') >= 2 )) || stop "less than 2 GB free"

improve() { python scripts/past_frames.py --data "$DATA/diver3d" --train "$DATA/fusion_boxes/train.json" --out "$TABLE" "$@" || stop "past_frames.py failed"; }

# boxes <tag> <name> <--set values ...>
boxes() {
    local tag="$1" name="$2"; shift 2
    FILE="$RUNS/$tag/eval/epoch_$EPOCH/val/all_$name/final_result/data/diver3d_val_pred.json"
    local log="$REPO/logs/fusion2__${tag}__$name.log"
    [[ -s "$FILE" && -f "$FILE.ok" ]] && { say "already done: boxes $tag $name"; return; }
    say "boxes for all val frames: $tag $name"
    (cd third_party/OpenPCDet/tools && python test.py --cfg_file "cfgs/diver3d_models/$C.yaml" --extra_tag "$tag" \
        --ckpt "$RUNS/$tag/ckpt/checkpoint_epoch_$EPOCH.pth" --eval_tag "all_$name" --workers 8 \
        --set DATA_CONFIG.SUBSAMPLE.test 1 "$@") > "$log" 2>&1 || { tail -15 "$log"; stop "test.py failed, see $log"; }
    [[ -s "$FILE" ]] || stop "no boxes written, see $log"
    touch "$FILE.ok"
}

say "sonar boxes + earlier frames"
improve sonar="$DATA/fusion_boxes/val.json"

ALL=(sonar="$DATA/fusion_boxes/val.json")
for part in all score; do
    for photo in nophoto photo; do
        tag="${photo}_${part}_s$SEED"; SET=()
        [[ $part == score ]] && SET+=(MODEL.FUSION.CORRECT score)
        [[ $photo == nophoto ]] && SET+=(MODEL.FUSION.USE_PHOTO False DATA_CONFIG.CAMERA.MODE none)
        say "training $tag"
        RESUME=1 SEED="$SEED" bash scripts/train.sh "$C" "$tag" --num_epochs_to_eval $EPOCH --wo_gpu_stat \
            --set OPTIMIZATION.NUM_EPOCHS $EPOCH ${SET[@]+"${SET[@]}"} > "logs/fusion2__$tag.log" 2>&1 || { tail -15 "logs/fusion2__$tag.log"; stop "training $tag failed"; }
        boxes "$tag" own ${SET[@]+"${SET[@]}"}; ALL+=("${photo}_$part=$FILE")
        if [[ $photo == photo ]]; then
            boxes "$tag" wrongphoto ${SET[@]+"${SET[@]}"} DATA_CONFIG.CAMERA.MODE wrong; ALL+=("wrongphoto_$part=$FILE")
        fi
    done
done
say "the table"
improve "${ALL[@]}"
say "ALL DONE"
