#!/usr/bin/env bash
# Honest sonar boxes for training the fusion stage (docs/FUSION.md, "Honest training boxes").
#   1. trains the best sonar recipe (Utonia-small, 6D head, copy-paste) three times, each without one third of the
#      train scenes (HOLD_OUT A, B, C)
#   2. each model writes its boxes for the third it never saw; the best sonar model (seed 666, all train scenes) writes val
#   3. collects them in third_party/OpenPCDet/data/fusion_boxes/{train,val}.json
#
#   tmux new -s folds
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_folds.sh
#
# Other boxes from the same models, e.g. with lower scores:  CUT=0.01 BOXDIR=fusion_boxes_c01 bash scripts/queue_folds.sh
# Interrupted? Run the same command again: finished parts are skipped, a half-finished run resumes.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
REPO="$PWD"; mkdir -p logs
exec > >(tee -a "logs/queue_folds__$(date +%Y%m%d-%H%M%S).log") 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=h3d_utonia_small_pre_lr2e-4_aug_ema_rot6d_paste
SEED="${SEED:-666}"; CUT="${CUT:-0.05}"; BOXDIR="${BOXDIR:-fusion_boxes}"; MIN_FREE_GB="${MIN_FREE_GB:-4}"
EVAL=fusion; [[ "$BOXDIR" == fusion_boxes ]] || EVAL="$BOXDIR"      # other boxes never overwrite the usual ones
[[ "$CUT" == 0.05 || "$BOXDIR" != fusion_boxes ]] || { echo "another CUT needs its own BOXDIR"; exit 1; }
OUT="$REPO/third_party/OpenPCDet/output/diver3d_models/$C"
DATA="$REPO/third_party/OpenPCDet/data"

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
stop() { say "STOP: $*"; exit 1; }
space() { local f; f=$(df -Pk . | awk 'NR==2{print int($4/1048576)}'); (( f >= MIN_FREE_GB )) || stop "only $f GB free (need $MIN_FREE_GB)"; }

[[ "$(readlink -f third_party/OpenPCDet/pcdet/datasets/diver3d)" == "$REPO/overlay/pcdet/datasets/diver3d" ]] || stop "overlay not linked: run scripts/setup_openpcdet.sh first"
[[ -f "$OUT/runP_s$SEED/ckpt/checkpoint_epoch_12.pth" ]] || stop "missing the best sonar model: $OUT/runP_s$SEED/ckpt/checkpoint_epoch_12.pth"
pgrep -f 'python (train|test)\.py' > /dev/null && stop "another run is using the GPU; start this again when it is done"

# boxes <tag> <name> <--set values ...>   writes $OUT/<tag>/eval/epoch_12/<split>/fusion_<name>/...; prints nothing if it was done
boxes() {
    local tag="$1" name="$2" split="$3" hold="$4"
    FILE="$OUT/$tag/eval/epoch_12/$split/${EVAL}_$name/final_result/data/diver3d_${split}_pred.json"
    local log="$REPO/logs/folds__${tag}__${EVAL}_$name.log"
    if [[ -s "$FILE" && -f "$FILE.ok" ]]; then say "already done: boxes $name"; return; fi
    say "writing boxes $name with $tag"
    (cd third_party/OpenPCDet/tools && python test.py --cfg_file "cfgs/diver3d_models/$C.yaml" --extra_tag "$tag" \
        --ckpt "$OUT/$tag/ckpt/checkpoint_epoch_12.pth" --eval_tag "${EVAL}_$name" --workers 8 \
        --set DATA_CONFIG.DATA_SPLIT.test "$split" DATA_CONFIG.SUBSAMPLE.test 1 DATA_CONFIG.HOLD_OUT "$hold" \
              MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH $CUT) > "$log" 2>&1 || { tail -15 "$log"; stop "test.py failed, see $log"; }
    [[ -s "$FILE" ]] || stop "no boxes written, see $log"
    touch "$FILE.ok"
}

boxes "runP_s$SEED" val val none; VAL="$FILE"
FILES=()
for g in A B C; do
    space
    tag="hold${g}_s$SEED"
    say "start  training without group $g"
    # evaluates epoch 12 only; PCDET_REPORT=0: these are helper models, not results for the report
    PCDET_STOP_EPOCH=12 RESUME=1 SEED="$SEED" KEEP_CKPTS="last" PCDET_REPORT=0 bash scripts/train.sh "$C" "$tag" \
        --num_epochs_to_eval 8 --wo_gpu_stat --set DATA_CONFIG.HOLD_OUT "$g" || stop "training without $g failed"
    boxes "$tag" "$g" train "$g"; FILES+=("$FILE")
done
say "collecting the boxes"
python scripts/make_fusion_boxes.py --data "$DATA/diver3d" --out "$DATA/$BOXDIR" --groups "${FILES[@]}" --val "$VAL" || stop "collecting failed"
say "ALL DONE: $DATA/$BOXDIR/train.json and val.json"
