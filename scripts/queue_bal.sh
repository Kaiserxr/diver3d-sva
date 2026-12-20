#!/usr/bin/env bash
# Posture-balanced training (docs/RESULTS.md, "6D rotation head"). The 6D head fails on upright divers, which are
# 23% of the training divers but 63% of val. These runs draw training frames so that upright, tilted and flat
# divers are shown equally often (DATA_CONFIG.BALANCE_POSTURE). Same epoch length, nothing else changes. ~7 h:
#   1. Utonia-small, 6D rotation head, balanced    compare with h3d_utonia_small_pre_lr2e-4_aug_ema_rot6d
#   2. Utonia-small, yaw-only head, balanced       compare with h3d_utonia_small_pre_lr2e-4_aug_ema
# Run 2 shows whether a gain comes from the balancing itself or only helps the 6D head.
#
#   tmux new -s bal
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_bal.sh
#   SEEDS="1234 2024" bash scripts/queue_bal.sh      # later, only if seed 666 helps (~14 h)
#
# Can be started while queue_rot6d.sh still runs: it waits for that queue to end first.
# Interrupted? Run the same command again: finished runs are skipped, a half-finished one resumes.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_bal__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
MIN_FREE_GB="${MIN_FREE_GB:-5}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

R=h3d_utonia_small_pre_lr2e-4_aug_ema_rot6d_bal
Y=h3d_utonia_small_pre_lr2e-4_aug_ema_bal
RUNS=()
for s in ${SEEDS:-666}; do RUNS+=("$R runP_s$s $s" "$Y runP_s$s $s"); done

for c in $R $Y; do
    [[ -f "third_party/OpenPCDet/tools/cfgs/diver3d_models/$c.yaml" ]] || { say "config $c not found: run  git pull  first"; exit 1; }
done
grep -q ema_update third_party/OpenPCDet/tools/train_utils/train_utils.py || {
    say "weight EMA patch [3h] missing: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
for w in utonia/utonia_small.pth; do
    [[ -s "pretrained/$w" ]] || { say "missing pretrained/$w: run  bash scripts/get_pretrained.sh utonia  first"; exit 1; }
done

if pgrep -f 'scripts/queue_rot6d\.sh' > /dev/null; then
    say "waiting for queue_rot6d.sh to finish; this queue starts by itself after it"
    while pgrep -f 'scripts/queue_rot6d\.sh' > /dev/null; do sleep 60; done
fi
if pgrep -f 'python train\.py' > /dev/null; then say "another training run is using the GPU; start this again when it is done"; exit 1; fi

[[ -f "$PLAN" && ! -f logs/queue_plan_before_bal.tsv ]] && cp "$PLAN" logs/queue_plan_before_bal.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for r in "${RUNS[@]}"; do read -r c t s <<< "$r"; printf '%s\t%s\t%s\t12\tposture balance\n' "$c" "$t" "$s"; done
} > "$PLAN"

check_disk() {
    local free; free=$(df -Pk . | awk 'NR==2{print int($4/1048576)}')
    (( free >= MIN_FREE_GB )) || { say "STOP: only ${free} GB free (need ${MIN_FREE_GB}). Free some space, then run this again."; report; exit 1; }
}

check_disk

for r in "${RUNS[@]}"; do
    read -r c t s <<< "$r"
    check_disk
    say "start  $c $t"
    PCDET_STOP_EPOCH=12 RESUME=1 SEED="$s" KEEP_CKPTS="last" bash scripts/train.sh "$c" "$t" \
        --num_epochs_to_eval 20 --wo_gpu_stat
    say "end    $c $t (exit $?)"
    report
    python scripts/rotation_errors.py --runs "${c%_bal}:$t" "$c:$t" || say "(rotation_errors.py failed)"
done
say "posture balance queue finished"
