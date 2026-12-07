#!/usr/bin/env bash
# Downloads the released encoder weights used by the *_pre configs (docs/HEAD3D_PLAN.md, pretrained
# section) into pretrained/ (git-ignored). Rerun-safe: files already there are skipped.
#
#   LitePT-S, nuScenes semantic segmentation   146 MB   MIT              h3d_litept_pre*
#   Sonata (PTv3 self-supervised, indoor)      434 MB   CC-BY-NC 4.0     h3d_sonata_pre*
#   DSVT-pillar, nuScenes (OpenPCDet model)    Google Drive (needs gdown)  h3d_dsvt_pre*
#   PTv3-base, nuScenes semantic segmentation  555 MB   Pointcept        h3d_ptv3nus_pre*
#   Utonia tiny + small (self-supervised)      37 + 149 MB  CC-BY-NC 4.0 h3d_utonia_*
#
# Usage: bash scripts/get_pretrained.sh [litept] [sonata] [dsvt] [ptv3] [utonia]   (no argument = all)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=pretrained
ARGS=("$@"); [ ${#ARGS[@]} -eq 0 ] && ARGS=(litept sonata dsvt ptv3 utonia)
want() { for a in "${ARGS[@]}"; do [ "$a" = "$1" ] && return 0; done; return 1; }

get() {   # get <url> <file under pretrained/>
    local dst="$OUT/$2"
    if [ -s "$dst" ]; then echo "have $dst"; return; fi
    mkdir -p "$(dirname "$dst")"
    echo "downloading $dst"
    # resumes a partial .part file; retries every error and drops stalled connections (slow lab link)
    until curl -fL -C - --retry 20 --retry-all-errors --speed-time 60 --speed-limit 1000 -o "$dst.part" "$1"; do
        echo "retrying in 30 s"; sleep 30
    done
    mv "$dst.part" "$dst"
}

if want litept; then
    get https://huggingface.co/prs-eth/LitePT/resolve/main/nuscenes-semseg-litept-small-v1m1/model/model_best.pth \
        litept/nuscenes-semseg-litept-small-v1m1.pth
fi
if want sonata; then
    get https://huggingface.co/facebook/sonata/resolve/main/sonata.pth sonata/sonata.pth
fi
if want ptv3; then
    get https://huggingface.co/Pointcept/PointTransformerV3/resolve/main/nuscenes-semseg-pt-v3m1-0-base/model/model_best.pth         ptv3/nuscenes-semseg-pt-v3m1-0-base.pth
fi
if want utonia; then
    get https://huggingface.co/Pointcept/Utonia/resolve/main/utonia_tiny.pth utonia/utonia_tiny.pth
    get https://huggingface.co/Pointcept/Utonia/resolve/main/utonia_small.pth utonia/utonia_small.pth
fi
if want dsvt; then
    dst="$OUT/dsvt/dsvt_nuscenes_pillar.pth"
    if [ -s "$dst" ]; then echo "have $dst"
    else
        mkdir -p "$OUT/dsvt"
        python -c "import gdown" 2>/dev/null || pip install -q gdown
        gdown 10d7c-uJxg5w4GN-JmRBQi4gQDwHiOHxP -O "$dst"
    fi
fi
ls -la "$OUT"/*/
