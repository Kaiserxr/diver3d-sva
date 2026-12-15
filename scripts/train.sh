#!/usr/bin/env bash
# Train one experiment and record everything needed to reproduce it.
#
#   bash scripts/train.sh <config name> <run tag> [extra train.py args]
#   e.g. bash scripts/train.sh pointpillar baseline_s666 --num_epochs_to_eval 20
#
# Seed: 666 by default. For another seed, set SEED and put it in the tag:
#   SEED=1234 bash scripts/train.sh pointpillar baseline_s1234 --num_epochs_to_eval 20
#
# Run it inside tmux (see LAB_RUNBOOK.md) so it survives a dropped AnyDesk session.
#
# Interrupted (reboot, crash)? Rerun the exact same command with RESUME=1 in front:
#   RESUME=1 bash scripts/train.sh pointpillar baseline_s666 --num_epochs_to_eval 20
# A run that already finished is skipped; a half-finished one continues from its last
# saved epoch (OpenPCDet restores the weights, optimizer and learning-rate schedule);
# a run with no checkpoints starts normally. So a whole queue can simply be rerun.
#
# Disk space: set KEEP_CKPTS to keep only some checkpoints once the run has finished and been
# scored (scores, predictions and logs are always kept), e.g.
#   KEEP_CKPTS="10 last" bash scripts/train.sh ...      # epoch 10 + final model, ~0.15 GB per run
# Without KEEP_CKPTS every epoch's checkpoint is kept (~1.4 GB per 20-epoch run).
#
# Outputs:
#   logs/<config>__<tag>__<time>.log          full console log (git commit, command, losses, scores)
#   third_party/OpenPCDet/output/diver3d_models/<config>/<tag>/
#       <config>.yaml   copy of the config used
#       log_train_*.txt OpenPCDet's own log, including the fully merged config
#       ckpt/           checkpoints, one per epoch
#       tensorboard/    curves for TensorBoard
#       eval/           per-epoch scores when --num_epochs_to_eval is given
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: bash scripts/train.sh <config name> <run tag> [extra train.py args]"; exit 1
fi
CFG_NAME="$1"; TAG="$2"; shift 2

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$REPO/third_party/OpenPCDet/tools"
CFG="cfgs/diver3d_models/$CFG_NAME.yaml"
OUT="$REPO/third_party/OpenPCDet/output/diver3d_models/$CFG_NAME/$TAG"

[[ -f "$TOOLS/$CFG" ]] || { echo "no such config: $TOOLS/$CFG"; exit 1; }
if [[ -f "$OUT/FINISHED" ]]; then
    echo "run '$TAG' already finished ($(cat "$OUT/FINISHED")); skipping"
    [[ "${RESUME:-0}" == 1 ]] && exit 0 || exit 1
fi
if [[ -d "$OUT/ckpt" ]] && ls "$OUT/ckpt"/*.pth >/dev/null 2>&1; then
    if [[ "${RESUME:-0}" == 1 ]]; then
        echo "run '$TAG' was interrupted: resuming from its latest checkpoint"
    else
        echo "run '$TAG' already has checkpoints in $OUT"
        echo "to continue it: RESUME=1 bash scripts/train.sh $CFG_NAME $TAG ..."
        echo "otherwise pick a new tag, or delete that folder to start over"; exit 1
    fi
fi

SEED="${SEED:-666}"
export PCDET_SEED="$SEED"                       # read by train.py (patched by setup_openpcdet.sh)
if ! grep -q PCDET_SEED "$TOOLS/train.py"; then
    echo "train.py doesn't read PCDET_SEED yet: rerun bash scripts/setup_openpcdet.sh <data dir>"; exit 1
fi

mkdir -p "$REPO/logs"
LOG="$REPO/logs/${CFG_NAME}__${TAG}__$(date +%Y%m%d-%H%M%S).log"
CMD=(python train.py --cfg_file "$CFG" --extra_tag "$TAG" --fix_random_seed --workers 8 "$@")

{
    echo "date:        $(date -Is)"
    echo "host:        $(hostname)"
    echo "repo commit: $(git -C "$REPO" rev-parse HEAD) ($(git -C "$REPO" status --porcelain | wc -l) uncommitted changes)"
    echo "openpcdet:   $(git -C "$REPO/third_party/OpenPCDet" rev-parse --short HEAD)"
    echo "gpu:         $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
    echo "seed:        $SEED"
    echo "resume:      ${RESUME:-0}"
    echo "command:     (cd $TOOLS && ${CMD[*]})"
    echo "output dir:  $OUT"
    echo
} | tee "$LOG"

cd "$TOOLS"
set +e
"${CMD[@]}" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
echo -e "\nfinished $(date -Is) with exit code $STATUS" | tee -a "$LOG"
[[ "$STATUS" == 0 ]] && echo "$(date -Is), log $LOG" > "$OUT/FINISHED"
# optional: once finished and scored, keep only some checkpoints (saves ~1.3 GB per run)
if [[ "$STATUS" == 0 && -n "${KEEP_CKPTS:-}" ]]; then
    bash "$REPO/scripts/prune_checkpoints.sh" --yes --keep "$KEEP_CKPTS" --sanity-keep "$KEEP_CKPTS" "$OUT" | tee -a "$LOG"
fi
# a finished run is never resumed: drop the optimizer state from its remaining checkpoints too
# (weights and scores untouched; about 2/3 of each file). PCDET_SLIM_CKPTS=0 keeps it.
if [[ "$STATUS" == 0 && "${PCDET_SLIM_CKPTS:-1}" == 1 ]]; then
    python "$REPO/overlay/tools/train_utils/ckpt_slim.py" --all --yes "$OUT" 2>&1 | tail -n 1 | tee -a "$LOG" || true
fi
# refresh logs/REPORT.md after every run, however the run was started (PCDET_REPORT=0 skips it)
if [[ "${PCDET_REPORT:-1}" == 1 ]]; then
    python "$REPO/scripts/report.py" > /dev/null 2>&1 && echo "logs/REPORT.md updated" | tee -a "$LOG" \
        || echo "(report update failed: run  python scripts/report.py  by hand)" | tee -a "$LOG"
fi
exit "$STATUS"
