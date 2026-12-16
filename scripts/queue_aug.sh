#!/usr/bin/env bash
# Augmentation and weight EMA on Utonia-tiny pretrained (docs/RESULTS.md, open plan 3). Seed 666,
# stop at epoch 12 like every other run, evaluated at score cut-off 0.1 (report.py also gives the
# 0.3 numbers from the same predictions, comparable with every earlier run). 4 runs, about 13 h.
#
#   tmux new -s aug
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_aug.sh
#
# Interrupted? Run the same command again: finished runs are skipped, a half-finished one resumes.
#   _aug       y-mirror, yaw +-5 deg, height shift (APC_TDC's recipe minus copy-paste and tilt)
#   _aug_ema   the same + weight EMA 0.999
#   _ema       weight EMA alone
#   _cut01     nothing new: the baseline, scored at 0.1 too (at 0.3 it was 0.411, seed 666)
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_aug__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
MIN_FREE_GB="${MIN_FREE_GB:-5}"      # stop before a run rather than let a full disk break every run
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

# config  tag  seed, most informative first
RUNS=("h3d_utonia_tiny_pre_lr2e-4_aug     runP_s666 666"
      "h3d_utonia_tiny_pre_lr2e-4_aug_ema runP_s666 666"
      "h3d_utonia_tiny_pre_lr2e-4_ema     runP_s666 666"
      "h3d_utonia_tiny_pre_lr2e-4_cut01   runP_s666 666")

for r in "${RUNS[@]}"; do
    read -r c _ _ <<< "$r"
    [[ -f "third_party/OpenPCDet/tools/cfgs/diver3d_models/$c.yaml" ]] || {
        say "config $c is not linked: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
done
grep -q ema_update third_party/OpenPCDet/tools/train_utils/train_utils.py || {
    say "weight EMA patch [3h] missing: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
[[ -s pretrained/utonia/utonia_tiny.pth ]] || { say "missing pretrained/utonia/utonia_tiny.pth: run  bash scripts/get_pretrained.sh utonia  first"; exit 1; }

[[ -f "$PLAN" && ! -f logs/queue_plan_before_aug.tsv ]] && cp "$PLAN" logs/queue_plan_before_aug.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for r in "${RUNS[@]}"; do
        read -r c t s <<< "$r"
        printf '%s\t%s\t%s\t12\tAugmentation + EMA\n' "$c" "$t" "$s"
    done
} > "$PLAN"

say "Augmentation queue starting; free disk: $(df -h . | awk 'NR==2{print $4}')"
for r in "${RUNS[@]}"; do
    read -r c t s <<< "$r"
    free=$(df -Pk . | awk 'NR==2{print int($4/1048576)}')
    if (( free < MIN_FREE_GB )); then
        say "STOP: only ${free} GB free (need ${MIN_FREE_GB}). Free some space, then run this script again."
        report; exit 1
    fi
    say "start  $c $t (${free} GB free)"
    PCDET_STOP_EPOCH=12 RESUME=1 SEED="$s" KEEP_CKPTS="last" bash scripts/train.sh "$c" "$t" \
        --num_epochs_to_eval 20 --wo_gpu_stat
    say "end    $c $t (exit $?)"
    report
done
say "Augmentation queue finished"
