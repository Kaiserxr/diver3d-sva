#!/usr/bin/env bash
# Confirm the pretrained results with more seeds, and redo the old encoder ranking at LR 2e-4
# (docs/HEAD3D_PLAN.md, "Confirming the winner"). Same pipeline and 12-epoch stop as queue_pre2.sh.
#
#   tmux new -s confirm
#   conda activate sva && cd ~/projects/diver3d-sva
#   bash scripts/setup_openpcdet.sh ~/data/diver3d_v2   # once: links the new configs
#   bash scripts/queue_confirm.sh
#
# Interrupted? Run the same command again: finished runs are skipped, a half-finished one resumes.
#   h3d_ptv3nus_pre / h3d_ptv3nus, seeds 1234 + 2024   is 0.450, and the gain from pretraining, real?
#   h3d_utonia_tiny_pre, seeds 1234 + 2024             is the small cheap model really close behind?
#   h3d_utonia_small_pre, seed 666                     does a bigger Utonia do better? (sanity passes
#                                                      at LR 2e-4: 0.99; it failed at 1e-3: 0.11)
#   h3d_ptv3 / hybrid_rope / sparseconv, seed 666      old scratch encoders, so far only run at LR 1e-3
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_confirm__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
MIN_FREE_GB="${MIN_FREE_GB:-5}"      # stop before a run rather than let a full disk break every run
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

# config  tag  seed, most informative first
RUNS=("h3d_ptv3nus_pre_lr2e-4      runP_s1234 1234"
      "h3d_ptv3nus_lr2e-4          runP_s1234 1234"
      "h3d_ptv3nus_pre_lr2e-4      runP_s2024 2024"
      "h3d_ptv3nus_lr2e-4          runP_s2024 2024"
      "h3d_utonia_tiny_pre_lr2e-4  runP_s1234 1234"
      "h3d_utonia_tiny_pre_lr2e-4  runP_s2024 2024"
      "h3d_utonia_small_pre_lr2e-4 runP_s666  666"
      "h3d_ptv3_lr2e-4             runH_s666  666"
      "h3d_hybrid_rope_lr2e-4      runH_s666  666"
      "h3d_sparseconv_lr2e-4       runH_s666  666")

for r in "${RUNS[@]}"; do
    read -r c _ _ <<< "$r"
    [[ -f "third_party/OpenPCDet/tools/cfgs/diver3d_models/$c.yaml" ]] || {
        say "config $c is not linked: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
done
for f in pretrained/ptv3/nuscenes-semseg-pt-v3m1-0-base.pth pretrained/utonia/utonia_tiny.pth \
         pretrained/utonia/utonia_small.pth; do
    [[ -s "$f" ]] || { say "missing $f: run  bash scripts/get_pretrained.sh ptv3 utonia  first"; exit 1; }
done

[[ -f "$PLAN" && ! -f logs/queue_plan_before_confirm.tsv ]] && cp "$PLAN" logs/queue_plan_before_confirm.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for r in "${RUNS[@]}"; do
        read -r c t s <<< "$r"
        printf '%s\t%s\t%s\t12\tmore seeds / LR 2e-4\n' "$c" "$t" "$s"
    done
} > "$PLAN"

say "confirmation queue starting; free disk: $(df -h . | awk 'NR==2{print $4}')"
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
say "confirmation queue finished"
