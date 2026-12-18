#!/usr/bin/env bash
# Full 3D rotation head (6D) vs the yaw-only head, with augmentation + EMA (docs/RESULTS.md, "6D
# rotation head"). The head predicts the diver's real tilted box; everything else is as in the matching
# *_aug_ema run, so each pair of runs differs only in the box the head predicts. About 20 h:
#   0. sanity check: memorise ~105 training frames (must reach APBEV@0.35 >= 0.8 or the queue stops)
#   1. Utonia-small, seeds 666 / 1234 / 2024    3.6 h each
#   2. Utonia-tiny,  seeds 666 / 1234 / 2024    3.0 h each
#
#   tmux new -s rot
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_rot6d.sh
#
# Can be started while queue_aug_all.sh (Sonata) still runs: it waits for that queue to end first.
# Interrupted? Run the same command again: finished runs are skipped, a half-finished one resumes.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_rot6d__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
MIN_FREE_GB="${MIN_FREE_GB:-5}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

S=h3d_utonia_small_pre_lr2e-4_aug_ema_rot6d
T=h3d_utonia_tiny_pre_lr2e-4_aug_ema_rot6d
SANITY=h3d_utonia_small_pre_lr2e-4_rot6d_overfit
RUNS=("$S runP_s666 666" "$S runP_s1234 1234" "$S runP_s2024 2024"
      "$T runP_s666 666" "$T runP_s1234 1234" "$T runP_s2024 2024")

for c in $S $T $SANITY; do
    [[ -f "third_party/OpenPCDet/tools/cfgs/diver3d_models/$c.yaml" ]] || { say "config $c not found: run  git pull  first"; exit 1; }
done
grep -q ema_update third_party/OpenPCDet/tools/train_utils/train_utils.py || {
    say "weight EMA patch [3h] missing: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
for w in utonia/utonia_tiny.pth utonia/utonia_small.pth; do
    [[ -s "pretrained/$w" ]] || { say "missing pretrained/$w: run  bash scripts/get_pretrained.sh utonia  first"; exit 1; }
done

if pgrep -f 'scripts/queue_aug_all\.sh' > /dev/null; then
    say "waiting for queue_aug_all.sh (Sonata) to finish; this queue starts by itself after it"
    while pgrep -f 'scripts/queue_aug_all\.sh' > /dev/null; do sleep 60; done
fi
if pgrep -f 'python train\.py' > /dev/null; then say "another training run is using the GPU; start this again when it is done"; exit 1; fi

[[ -f "$PLAN" && ! -f logs/queue_plan_before_rot6d.tsv ]] && cp "$PLAN" logs/queue_plan_before_rot6d.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for r in "${RUNS[@]}"; do read -r c t s <<< "$r"; printf '%s\t%s\t%s\t12\t6D rotation head\n' "$c" "$t" "$s"; done
} > "$PLAN"

check_disk() {
    local free; free=$(df -Pk . | awk 'NR==2{print int($4/1048576)}')
    (( free >= MIN_FREE_GB )) || { say "STOP: only ${free} GB free (need ${MIN_FREE_GB}). Free some space, then run this again."; report; exit 1; }
}

check_disk
say "sanity $SANITY"
RESUME=1 KEEP_CKPTS="last" bash scripts/train.sh "$SANITY" sanity --num_epochs_to_eval 5 --max_ckpt_save_num 5 || {
    say "STOP: the sanity run crashed"; exit 1; }
v=$(grep -hE '^\s+APBEV@0.35' logs/"${SANITY}"__sanity__*.log | tail -1 | awk '{print $2}')
say "sanity scores: $(grep -hE '^\s+(SDS|AP3D@0.35|AP3D@0.50|APBEV@0.35|AOE3D_deg|TILT_deg) ' logs/"${SANITY}"__sanity__*.log | tail -6 | xargs)"
awk -v v="${v:-0}" 'BEGIN{exit !(v + 0 >= 0.8)}' || { say "STOP: sanity check not passed (APBEV@0.35 = ${v:-none})"; exit 1; }

for r in "${RUNS[@]}"; do
    read -r c t s <<< "$r"
    check_disk
    say "start  $c $t"
    PCDET_STOP_EPOCH=12 RESUME=1 SEED="$s" KEEP_CKPTS="last" bash scripts/train.sh "$c" "$t" \
        --num_epochs_to_eval 20 --wo_gpu_stat
    say "end    $c $t (exit $?)"
    report
done
say "6D rotation queue finished"
