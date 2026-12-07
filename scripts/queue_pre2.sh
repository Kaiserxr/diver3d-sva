#!/usr/bin/env bash
# Pretrained encoders, part 2 (docs/HEAD3D_PLAN.md, pretrained section). Same pipeline, data, 12-epoch
# stop and seed as queue_pre.sh (tag runP). A separate script so queue_pre.sh is never edited while it
# runs; start this one after it:
#
#   tmux new -s pre2
#   conda activate sva && cd ~/projects/diver3d-sva
#   bash scripts/setup_openpcdet.sh ~/data/diver3d_v2   # once: links Utonia
#   bash scripts/get_pretrained.sh ptv3 utonia          # once: 555 MB + 37 MB + 149 MB
#   bash scripts/queue_pre2.sh
#
# Part 1 found pretrained LitePT at LR 2e-4 = 0.402 vs 0.262 from scratch at LR 1e-3. So here every
# pretrained run uses LR 2e-4 and is paired with the SAME network FROM SCRATCH AT THE SAME LR 2e-4:
#   LitePT-S   nuScenes seg       control only: h3d_litept_lr2e-4 (is the gain the weights or the LR?)
#   PTv3-base  nuScenes seg       h3d_ptv3nus_pre_lr2e-4      vs h3d_ptv3nus_lr2e-4     (46M)
#   Utonia-t   self-sup., all     h3d_utonia_tiny_pre_lr2e-4  vs h3d_utonia_tiny_lr2e-4 (9.3M)
#   Sonata     self-sup., indoor  h3d_sonata_pre_lr2e-4       vs h3d_sonata_lr2e-4      (108M; part 1 ran
#                                 out of GPU memory, fixed by fused attention)
#   Utonia-s   self-sup., all     h3d_utonia_small_pre_lr2e-4                           (37M, no twin)
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_pre2__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
TAG=runP_s666
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation for the big encoders

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

[[ -e third_party/OpenPCDet/pcdet/models/backbones_3d/utonia ]] || {
    say "Utonia is not linked: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
for f in pretrained/ptv3/nuscenes-semseg-pt-v3m1-0-base.pth pretrained/utonia/utonia_tiny.pth \
         pretrained/utonia/utonia_small.pth pretrained/sonata/sonata.pth; do
    [[ -s "$f" ]] || { say "missing $f: run  bash scripts/get_pretrained.sh  first"; exit 1; }
done

run() {   # run <config>
    say "start  $1 $TAG"
    PCDET_STOP_EPOCH=12 RESUME=1 SEED=666 KEEP_CKPTS="10 last" bash scripts/train.sh "$1" "$TAG" \
        --num_epochs_to_eval 20 --wo_gpu_stat
    say "end    $1 $TAG (exit $?)"
    report
}

sanity_ok() {   # sanity_ok <config>: memorise 105 frames; pass if APBEV@0.35 at the last epoch >= 0.8
    say "sanity ${1}_overfit"
    RESUME=1 KEEP_CKPTS="last" bash scripts/train.sh "${1}_overfit" sanity --num_epochs_to_eval 5 \
        --max_ckpt_save_num 5 || { say "sanity ${1}: training failed"; return 1; }
    local log v
    log=$(ls -t logs/"${1}"_overfit__sanity__*.log 2>/dev/null | head -1)
    grep -hE '^(PTv3|utonia|sonata): ' "$log" 2>/dev/null | head -2 | cut -c1-300      # what was loaded
    v=$(grep -hE '^\s+APBEV@0.35' logs/"${1}"_overfit__sanity__*.log 2>/dev/null | tail -1 | awk '{print $2}')
    if awk -v v="${v:-0}" 'BEGIN{exit !(v + 0 >= 0.8)}'; then
        say "sanity ${1}: passed (APBEV@0.35 = $v)"; return 0
    fi
    say "sanity ${1}: NOT passed (APBEV@0.35 = ${v:-none}); skipping its runs"; return 1
}

# runs in order of how much they tell us; each needs the sanity config named in SANITY_OF to pass
RUNS=(h3d_litept_lr2e-4
      h3d_ptv3nus_pre_lr2e-4 h3d_ptv3nus_lr2e-4
      h3d_utonia_tiny_pre_lr2e-4 h3d_utonia_tiny_lr2e-4
      h3d_sonata_pre_lr2e-4 h3d_utonia_small_pre_lr2e-4
      h3d_sonata_lr2e-4)
declare -A SANITY_OF=([h3d_litept_lr2e-4]=none
    [h3d_ptv3nus_pre_lr2e-4]=h3d_ptv3nus_pre [h3d_ptv3nus_lr2e-4]=h3d_ptv3nus_pre
    [h3d_utonia_tiny_pre_lr2e-4]=h3d_utonia_tiny_pre [h3d_utonia_tiny_lr2e-4]=h3d_utonia_tiny_pre
    [h3d_sonata_pre_lr2e-4]=h3d_sonata_pre [h3d_sonata_lr2e-4]=h3d_sonata_pre
    [h3d_utonia_small_pre_lr2e-4]=h3d_utonia_small_pre)

[[ -f "$PLAN" && ! -f logs/queue_plan_before_pre2.tsv ]] && cp "$PLAN" logs/queue_plan_before_pre2.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for c in "${RUNS[@]}"; do printf '%s\t%s\t666\t12\tpretrained vs scratch, LR 2e-4\n' "$c" "$TAG"; done
} > "$PLAN"

say "pretrained queue 2 starting; free disk: $(df -h . | awk 'NR==2{print $4}')"
declare -A PASSED=([none]=1)          # LitePT's code already passed sanity in part 1
# Sonata's part-1 sanity crashed before saving anything, so train.sh simply starts it again
for s in h3d_ptv3nus_pre h3d_utonia_tiny_pre h3d_sonata_pre h3d_utonia_small_pre; do
    if sanity_ok "$s"; then PASSED[$s]=1; fi
done
report

for c in "${RUNS[@]}"; do
    if [[ -n "${PASSED[${SANITY_OF[$c]}]:-}" ]]; then run "$c"; else say "skip   $c (sanity ${SANITY_OF[$c]} failed)"; fi
done
say "pretrained queue 2 finished"
