#!/usr/bin/env bash
# Pretrained-encoder experiment (docs/HEAD3D_PLAN.md, pretrained section): does starting the encoder
# from released weights beat training it from scratch?  Same 3D-head pipeline as queue_h3d.sh
# (points -> tokens -> encoder -> CenterHead3D), same data, same 12-epoch stop, seed 666.
#
#   tmux new -s pre
#   conda activate sva && cd ~/projects/diver3d-sva
#   bash scripts/setup_openpcdet.sh <data dir>      # once: links + registers LitePTBackbone, SonataBackbone
#   bash scripts/get_pretrained.sh                  # once: LitePT 146 MB, Sonata 434 MB, DSVT (Google Drive)
#   bash scripts/queue_pre.sh
#
# Progress / results:  cat logs/REPORT.md      (tag runP)
#
# Pairs (pretrained vs the same network from scratch):
#   LitePT-S  nuScenes seg   h3d_litept_pre   vs h3d_litept   (new here)
#   Sonata    self-sup.      h3d_sonata_pre   vs h3d_sonata   (new here; ~108M params, slowest)
#   DSVT      nuScenes det   h3d_dsvt_pre     vs h3d_dsvt     (scratch already done: runH_s666)
# plus *_pre_lr2e-4: the same fine-tune at a 5x lower LR (keeps more of the pretrained weights).
#
# Order: sanity for each new piece of code, then the runs, most informative first.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_pre__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
TAG=runP_s666

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

grep -q SonataBackbone third_party/OpenPCDet/pcdet/models/backbones_3d/__init__.py 2>/dev/null || {
    say "LitePTBackbone / SonataBackbone not registered: run  bash scripts/setup_openpcdet.sh <data dir>  first"; exit 1; }
for f in pretrained/litept/nuscenes-semseg-litept-small-v1m1.pth pretrained/sonata/sonata.pth pretrained/dsvt/dsvt_nuscenes_pillar.pth; do
    [[ -s "$f" ]] || { say "missing $f: run  bash scripts/get_pretrained.sh  first"; exit 1; }
done

extra() {   # extra train.py args for a config: DSVT loads its weights through OpenPCDet's own loader
    case "$1" in h3d_dsvt_pre*) echo "--pretrained_model $PWD/pretrained/dsvt/dsvt_nuscenes_pillar.pth";; esac
}

run() {   # run <config>
    say "start  $1 $TAG"
    # shellcheck disable=SC2046
    PCDET_STOP_EPOCH=12 RESUME=1 SEED=666 KEEP_CKPTS="10 last" bash scripts/train.sh "$1" "$TAG" \
        --num_epochs_to_eval 20 --wo_gpu_stat $(extra "$1")
    say "end    $1 $TAG (exit $?)"
    report
}

sanity_ok() {   # sanity_ok <config>: memorise 105 frames; pass if APBEV@0.35 at the last epoch >= 0.8
    say "sanity ${1}_overfit"
    # shellcheck disable=SC2046
    RESUME=1 KEEP_CKPTS="last" bash scripts/train.sh "${1}_overfit" sanity --num_epochs_to_eval 5 \
        --max_ckpt_save_num 5 $(extra "$1") || { say "sanity ${1}: training failed"; return 1; }
    local log v
    log=$(ls -t logs/"${1}"_overfit__sanity__*.log 2>/dev/null | head -1)
    # what was loaded: our wrappers print one line; OpenPCDet's loader prints "==> Done (loaded a/b)"
    grep -hE '^(LitePT|Sonata): |==> Done \(loaded' "$log" 2>/dev/null | head -3 | cut -c1-300
    v=$(grep -hE '^\s+APBEV@0.35' logs/"${1}"_overfit__sanity__*.log 2>/dev/null | tail -1 | awk '{print $2}')
    if awk -v v="${v:-0}" 'BEGIN{exit !(v + 0 >= 0.8)}'; then
        say "sanity ${1}: passed (APBEV@0.35 = $v)"; return 0
    fi
    say "sanity ${1}: NOT passed (APBEV@0.35 = ${v:-none}); skipping its runs"; return 1
}

# runs in order; each needs the sanity config named after it in SANITY_OF to have passed
RUNS=(h3d_litept_pre h3d_litept h3d_sonata_pre h3d_dsvt_pre
      h3d_litept_pre_lr2e-4 h3d_sonata_pre_lr2e-4 h3d_dsvt_pre_lr2e-4 h3d_sonata)
declare -A SANITY_OF=([h3d_litept_pre]=h3d_litept_pre [h3d_litept]=h3d_litept_pre
    [h3d_litept_pre_lr2e-4]=h3d_litept_pre [h3d_sonata_pre]=h3d_sonata_pre [h3d_sonata]=h3d_sonata_pre
    [h3d_sonata_pre_lr2e-4]=h3d_sonata_pre [h3d_dsvt_pre]=h3d_dsvt_pre [h3d_dsvt_pre_lr2e-4]=h3d_dsvt_pre)

[[ -f "$PLAN" && ! -f logs/queue_plan_before_pre.tsv ]] && cp "$PLAN" logs/queue_plan_before_pre.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for c in "${RUNS[@]}"; do printf '%s\t%s\t666\t12\tpretrained vs scratch\n' "$c" "$TAG"; done
} > "$PLAN"

say "pretrained queue starting; free disk: $(df -h . | awk 'NR==2{print $4}')"
declare -A PASSED
for s in h3d_litept_pre h3d_sonata_pre h3d_dsvt_pre; do
    if sanity_ok "$s"; then PASSED[$s]=1; fi
done
report

for c in "${RUNS[@]}"; do
    if [[ -n "${PASSED[${SANITY_OF[$c]}]:-}" ]]; then run "$c"; else say "skip   $c (sanity ${SANITY_OF[$c]} failed)"; fi
done
say "pretrained queue finished"
