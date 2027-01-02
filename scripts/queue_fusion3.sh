#!/usr/bin/env bash
# Photo stage AFTER the earlier-frames step (docs/FUSION.md, "Third round"). One GPU, needs queue_fusion2.sh's first step.
#   boxes of the sonar model -> past_frames.py "past" -> photo stage with a diver map   (train boxes: held-out models, as always)
# Trains without and with the photo, last epoch, then also the photo model with photos of another scene.
#   PARTS="all score" SEEDS="666 1234" bash scripts/queue_fusion3.sh
# Interrupted? Run the same command again.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
REPO="$PWD"; C=fusion_boxes_dinov3s_v3; EPOCH=3
DATA="$REPO/third_party/OpenPCDet/data"; OUT="$REPO/third_party/OpenPCDet/output"; RUNS="$OUT/diver3d_models/$C"; BOX="$DATA/fusion_boxes_past"
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
stop() { say "STOP: $*"; exit 1; }
pgrep -f 'python (train|test)\.py' > /dev/null && stop "another run is using the GPU"
(( $(df -Pk . | awk 'NR==2{print int($4/1048576)}') >= 2 )) || stop "less than 2 GB free"

if [[ ! -f "$BOX/ok" ]]; then
    say "boxes after the earlier-frames step"
    python scripts/past_frames.py --data "$DATA/diver3d" --train "$DATA/fusion_boxes/train.json" --out "$OUT/fusion2_s666" --write "$BOX" sonar="$DATA/fusion_boxes/val.json" || stop "past_frames.py failed"
    touch "$BOX/ok"
fi
boxes() {   # <tag> <name> <--set values ...>
    local tag="$1" name="$2"; shift 2
    FILE="$RUNS/$tag/eval/epoch_$EPOCH/val/all_$name/final_result/data/diver3d_val_pred.json"
    [[ -s "$FILE" && -f "$FILE.ok" ]] && return
    say "boxes for all val frames: $tag $name"
    (cd third_party/OpenPCDet/tools && python test.py --cfg_file "cfgs/diver3d_models/$C.yaml" --extra_tag "$tag" --ckpt "$RUNS/$tag/ckpt/checkpoint_epoch_$EPOCH.pth" \
        --eval_tag "all_$name" --workers 8 --set DATA_CONFIG.SUBSAMPLE.test 1 "$@") > "logs/fusion3__${tag}__$name.log" 2>&1 || { tail -15 "logs/fusion3__${tag}__$name.log"; stop "test.py failed"; }
    touch "$FILE.ok"
}
ALL=(past_only="$BOX/val.json")
for seed in ${SEEDS:-666}; do for part in ${PARTS:-all}; do for photo in nophoto photo; do
    tag="${photo}_${part}_s$seed"; SET=()
    [[ $part == score ]] && SET+=(MODEL.FUSION.CORRECT score)
    [[ $photo == nophoto ]] && SET+=(MODEL.FUSION.USE_PHOTO False DATA_CONFIG.CAMERA.MODE none)
    say "training $tag"
    RESUME=1 SEED="$seed" KEEP_CKPTS="last" bash scripts/train.sh "$C" "$tag" --num_epochs_to_eval $EPOCH --wo_gpu_stat --set OPTIMIZATION.NUM_EPOCHS $EPOCH ${SET[@]+"${SET[@]}"} \
        > "logs/fusion3__$tag.log" 2>&1 || { tail -15 "logs/fusion3__$tag.log"; stop "training $tag failed"; }
    grep -hE '^ +(SDS|AP3D@0.35|AP3D@0.50) ' "logs/fusion3__$tag.log" | paste - - -
    boxes "$tag" own ${SET[@]+"${SET[@]}"}; ALL+=("$tag=$FILE")
    if [[ $photo == photo ]]; then boxes "$tag" wrongphoto ${SET[@]+"${SET[@]}"} DATA_CONFIG.CAMERA.MODE wrong; ALL+=("wrongphoto_${part}_s$seed=$FILE"); fi
done; done; done
python scripts/past_frames.py --data "$DATA/diver3d" --train "$DATA/fusion_boxes/train.json" --out "$OUT/fusion2_s666" --only-given "${ALL[@]}" || stop "scoring failed"
say "ALL DONE"
