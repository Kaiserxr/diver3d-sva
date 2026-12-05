#!/usr/bin/env bash
# 3D-head experiment (docs/HEAD3D_PLAN.md): which transformer encoder is best when it is the ONLY
# encoder?  points -> voxel means -> encoder -> CenterHead3D. No VoxelNet, no height collapse, no BEV
# backbone, no augmentation. Unattended, rerun-safe (finished runs are skipped, interrupted ones resume).
#
#   tmux new -s h3d
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_h3d.sh
#
# Progress / results:  cat logs/REPORT.md      (tag runH)
#
# Before the first run: rerun  bash scripts/setup_openpcdet.sh <data dir>  once, so OpenPCDet links and
# registers VoxelMeanVFE, VoxelToGrid3D and CenterHead3D.
#
# Order:
#   1. sanity check for every encoder (memorise ~105 frames; pass if APBEV@0.35 >= 0.8). A model that
#      fails is skipped, so a broken config costs ~minutes, not a day.
#   2. seed 666 for every encoder that passed: epochs 1-12 of the 20-epoch schedule (as runG).
#   Seeds 1234 / 2024 for the best few are a separate decision once seed 666 is in.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_h3d__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

grep -q CenterHead3D third_party/OpenPCDet/pcdet/models/dense_heads/__init__.py 2>/dev/null || {
    say "CenterHead3D is not registered: run  bash scripts/setup_openpcdet.sh <data dir>  first"; exit 1; }

run() {   # run <config> <tag> <seed>
    say "start  $1 $2"
    PCDET_STOP_EPOCH=12 RESUME=1 SEED="$3" KEEP_CKPTS="10 last" bash scripts/train.sh "$1" "$2" \
        --num_epochs_to_eval 20 --wo_gpu_stat
    say "end    $1 $2 (exit $?)"
    report
}

sanity_ok() {   # sanity_ok <config>: memorise 105 frames; pass if APBEV@0.35 at the last epoch >= 0.8
    say "sanity ${1}_overfit"
    RESUME=1 KEEP_CKPTS="last" bash scripts/train.sh "${1}_overfit" sanity --num_epochs_to_eval 5 \
        --max_ckpt_save_num 5 || { say "sanity ${1}: training failed"; return 1; }
    local v
    v=$(grep -hE '^\s+APBEV@0.35' logs/"${1}"_overfit__sanity__*.log 2>/dev/null | tail -1 | awk '{print $2}')
    if awk -v v="${v:-0}" 'BEGIN{exit !(v + 0 >= 0.8)}'; then
        say "sanity ${1}: passed (APBEV@0.35 = $v)"; return 0
    fi
    say "sanity ${1}: NOT passed (APBEV@0.35 = ${v:-none}); skipping its runs"; return 1
}

# control first (the number every encoder is compared with), then the attention encoders, then the
# other no-attention references
MODELS=(h3d_sparseconv
        h3d_dsvt h3d_sst h3d_ptv3 h3d_ptv3_points h3d_hybrid_rope h3d_hybrid_cpe h3d_dense_na h3d_dense_hybrid
        h3d_dense_conv h3d_dense_densea h3d_dense_identity)

[[ -f "$PLAN" && ! -f logs/queue_plan_before_h3d.tsv ]] && cp "$PLAN" logs/queue_plan_before_h3d.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for c in "${MODELS[@]}"; do printf '%s\trunH_s666\t666\t12\t3D head seed 1\n' "$c"; done
} > "$PLAN"

say "3D-head queue starting; free disk: $(df -h . | awk 'NR==2{print $4}')"
OK=()
for c in "${MODELS[@]}"; do
    if sanity_ok "$c"; then OK+=("$c"); fi
done
say "passed sanity: ${OK[*]:-none}"
report

for c in "${OK[@]}"; do run "$c" runH_s666 666; done
say "3D-head queue finished"
