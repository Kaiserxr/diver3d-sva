#!/usr/bin/env bash
# Encoder comparison rerun with augmentation + weight EMA (docs/RESULTS.md, "Augmentation and weight
# EMA": Utonia-tiny 0.628 vs 0.411 on seed 666). Every encoder gets the same recipe and protocol: LR 2e-4,
# stop at epoch 12, seeds 666 / 1234 / 2024, evaluated at score cut-off 0.1 (report.py also gives the 0.3
# numbers from the same predictions). 14 runs, about 70 h:
#   1. Utonia-tiny seeds 1234 + 2024: confirms the seed-666 result                         ~6 h
#   2. seed 666 of Utonia-small, PTv3-nuScenes, LitePT-S: first ranking early             ~10 h
#   3. seeds 1234 + 2024 of those three                                                   ~21 h
#   4. Sonata, 3 seeds (11 h each); last so it can be stopped if the GPU is needed        ~34 h
#
#   tmux new -s augall
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/queue_aug_all.sh
#
# Interrupted? Run the same command again: finished runs are skipped, a half-finished one resumes.
# To stop before Sonata: Ctrl-C in the tmux window once the LitePT seed-2024 run has ended.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
QLOG="logs/queue_aug_all__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$QLOG") 2>&1
PLAN=logs/queue_plan.tsv
MIN_FREE_GB="${MIN_FREE_GB:-5}"      # stop before a run rather than let a full disk break every run
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
report() { python scripts/report.py --data third_party/OpenPCDet/data/diver3d > /dev/null 2>&1 || say "(report update failed)"; }

T=h3d_utonia_tiny_pre_lr2e-4_aug_ema
S=h3d_utonia_small_pre_lr2e-4_aug_ema
P=h3d_ptv3nus_pre_lr2e-4_aug_ema
L=h3d_litept_pre_lr2e-4_aug_ema
N=h3d_sonata_pre_lr2e-4_aug_ema
# config  tag  seed  stage
RUNS=("$T runP_s1234 1234 1-confirm"   "$T runP_s2024 2024 1-confirm"
      "$S runP_s666  666  2-first-seed" "$P runP_s666  666  2-first-seed" "$L runP_s666  666  2-first-seed"
      "$S runP_s1234 1234 3-seeds" "$P runP_s1234 1234 3-seeds" "$L runP_s1234 1234 3-seeds"
      "$S runP_s2024 2024 3-seeds" "$P runP_s2024 2024 3-seeds" "$L runP_s2024 2024 3-seeds"
      "$N runP_s666  666  4-sonata" "$N runP_s1234 1234 4-sonata" "$N runP_s2024 2024 4-sonata")

for c in $T $S $P $L $N; do
    [[ -f "third_party/OpenPCDet/tools/cfgs/diver3d_models/$c.yaml" ]] || {
        say "config $c not found: run  git pull  (and  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2)  first"; exit 1; }
done
grep -q ema_update third_party/OpenPCDet/tools/train_utils/train_utils.py || {
    say "weight EMA patch [3h] missing: run  bash scripts/setup_openpcdet.sh ~/data/diver3d_v2  first"; exit 1; }
for w in utonia/utonia_tiny.pth utonia/utonia_small.pth ptv3/nuscenes-semseg-pt-v3m1-0-base.pth \
         litept/nuscenes-semseg-litept-small-v1m1.pth sonata/sonata.pth; do
    [[ -s "pretrained/$w" ]] || { say "missing pretrained/$w: run  bash scripts/get_pretrained.sh  first"; exit 1; }
done

[[ -f "$PLAN" && ! -f logs/queue_plan_before_aug_all.tsv ]] && cp "$PLAN" logs/queue_plan_before_aug_all.tsv
{
    printf '# config\ttag\tseed\tepochs\tstage\n'
    for r in "${RUNS[@]}"; do
        read -r c t s g <<< "$r"
        printf '%s\t%s\t%s\t12\tAug + EMA, all encoders (%s)\n' "$c" "$t" "$s" "$g"
    done
} > "$PLAN"

say "Aug + EMA encoder queue starting (${#RUNS[@]} runs, ~70 h); free disk: $(df -h . | awk 'NR==2{print $4}')"
for r in "${RUNS[@]}"; do
    read -r c t s g <<< "$r"
    free=$(df -Pk . | awk 'NR==2{print int($4/1048576)}')
    if (( free < MIN_FREE_GB )); then
        say "STOP: only ${free} GB free (need ${MIN_FREE_GB}). Free some space, then run this script again."
        report; exit 1
    fi
    say "start  [$g] $c $t (${free} GB free)"
    PCDET_STOP_EPOCH=12 RESUME=1 SEED="$s" KEEP_CKPTS="last" bash scripts/train.sh "$c" "$t" \
        --num_epochs_to_eval 20 --wo_gpu_stat
    say "end    [$g] $c $t (exit $?)"
    report
done
say "Aug + EMA encoder queue finished"
