#!/usr/bin/env bash
# Set up OpenPCDet with our Diver3D add-ons. Safe to run more than once.
#
#   bash scripts/setup_openpcdet.sh /path/to/diver3d_v2
#
# What it does, in plain terms:
#   1. Downloads OpenPCDet into third_party/OpenPCDet, pinned to one exact commit
#      so every machine runs the same library code.
#   2. Links our files (overlay/) into it. They are *links*, not copies, so an edit
#      on either side is the same file and git sees it in this repo.
#   3. Registers our classes in OpenPCDet's lists: Diver3DDataset (dataset);
#      SonarSparseMiddle, SonarHybridMiddle, PTv3Backbone, SSTBackbone (3D middle stages);
#      VoxelColumnMaxScatter (voxels -> BEV). Also makes the unused
#      Argoverse 2 loader optional (it would otherwise require av2 + kornia).
#      Also lets tools/train.py read its random seed from $PCDET_SEED (default 666).
#   4. Replaces np.int / np.float (removed in numpy >= 1.24) with int / float.
#   5. Links the Diver3D data folder to third_party/OpenPCDet/data/diver3d.
#      The data itself is never copied or modified.
#
# It does NOT build the CUDA extensions; that is `pip install --no-build-isolation -e .`,
# run afterwards inside the conda environment (see LAB_RUNBOOK.md).
set -euo pipefail

OPENPCDET_URL="https://github.com/open-mmlab/OpenPCDet.git"
OPENPCDET_COMMIT="233f849829b6ac19afb8af8837a0246890908755"   # master, 2025-10-08

DATA_ROOT="${1:-}"
if [[ -z "$DATA_ROOT" || ! -f "$DATA_ROOT/splits.json" ]]; then
    echo "usage: bash scripts/setup_openpcdet.sh /path/to/diver3d_v2"
    echo "       (the folder that contains splits.json, scenes/, annotations/, tools/)"
    exit 1
fi
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PCDET="$REPO/third_party/OpenPCDet"

# 1. OpenPCDet at the pinned commit
if [[ ! -d "$PCDET/.git" ]]; then
    git clone "$OPENPCDET_URL" "$PCDET"
fi
git -C "$PCDET" fetch --quiet origin
git -C "$PCDET" checkout --quiet "$OPENPCDET_COMMIT"
echo "[1/5] OpenPCDet at $(git -C "$PCDET" rev-parse --short HEAD)"

# 2. link overlay files into OpenPCDet
link() {   # link <path relative to overlay/ and to OpenPCDet/>
    local src="$REPO/overlay/$1" dst="$PCDET/$1"
    mkdir -p "$(dirname "$dst")"
    if [[ -e "$dst" && ! -L "$dst" ]]; then
        echo "refusing to replace a real file/folder: $dst"; exit 1
    fi
    ln -sfn "$src" "$dst"
}
link pcdet/datasets/diver3d
link pcdet/models/backbones_3d/sonar_sparse_middle.py
link pcdet/models/backbones_3d/sonar_hybrid_middle.py
link pcdet/models/backbones_3d/voxel_global_attention.py
link pcdet/models/backbones_3d/ptv3_backbone.py
link pcdet/models/backbones_3d/ptv3
link pcdet/models/backbones_3d/sst_backbone.py
link pcdet/models/backbones_3d/dense_mixer_middle.py
link pcdet/models/backbones_2d/map_to_bev/voxel_column_max.py
link pcdet/models/backbones_2d/map_to_bev/dense_bev_passthrough.py
link pcdet/models/backbones_3d/vfe/voxel_mean_vfe.py
link pcdet/models/backbones_2d/map_to_bev/voxel_to_grid_3d.py
link pcdet/models/dense_heads/center_head_3d.py
link tools/train_utils/ckpt_slim.py
link tools/train_utils/ckpt_ema.py
link pcdet/models/backbones_3d/litept_backbone.py
link pcdet/models/backbones_3d/litept
link pcdet/models/backbones_3d/sonata_backbone.py
link pcdet/models/backbones_3d/sonata
link pcdet/models/backbones_3d/utonia
link pcdet/models/fshnet
link pcdet/models/fusion
link pcdet/models/detectors/sonar_camera_fusion.py
link tools/cfgs/dataset_configs/diver3d_dataset.yaml
link tools/cfgs/diver3d_models
echo "[2/5] overlay linked"

# 3. register the dataset class
python3 - "$PCDET/pcdet/datasets/__init__.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
if 'Diver3DDataset' not in s:
    s = s.replace("from .custom.custom_dataset import CustomDataset\n",
                  "from .custom.custom_dataset import CustomDataset\n"
                  "from .diver3d.diver3d_dataset import Diver3DDataset\n", 1)
    s = s.replace("    'Argo2Dataset': Argo2Dataset\n",
                  "    'Argo2Dataset': Argo2Dataset,\n"
                  "    'Diver3DDataset': Diver3DDataset\n", 1)
    if 'Diver3DDataset' not in s or "'Diver3DDataset': Diver3DDataset" not in s:
        sys.exit('could not register Diver3DDataset: OpenPCDet __init__.py changed shape')
# The Argoverse 2 loader needs the av2 + kornia packages just to import pcdet.datasets.
# Diver3D never uses it, so make that one import optional instead of installing them.
argo = "from .argo2.argo2_dataset import Argo2Dataset\n"
if argo in s and 'Argo2Dataset = None' not in s:
    s = s.replace(argo, "try:\n    " + argo +
                  "except ImportError:  # needs av2 + kornia; unused for Diver3D\n"
                  "    Argo2Dataset = None\n", 1)
open(p, 'w', encoding='utf-8').write(s)
EOF

# ... and register our model modules in OpenPCDet's lookup tables (an `__all__` dict per folder)
register() {   # register <__init__.py relative to OpenPCDet/pcdet/models> <module>:<Class> ...
    python3 - "$PCDET/pcdet/models/$1" "${@:2}" <<'EOF'
import sys
p, entries = sys.argv[1], [e.split(':') for e in sys.argv[2:]]
s = open(p, encoding='utf-8').read()
for module, cls in entries:
    if f"'{cls}': {cls}" in s:
        continue                                   # already registered (rerun)
    head = s.index('\n__all__ = {')
    s = s[:head] + f'\nfrom .{module} import {cls}' + s[head:]
    close = s.index('\n}', s.index('\n__all__ = {'))
    s = s[:close] + f"\n    '{cls}': {cls}," + s[close:]
    if s.count(f"'{cls}': {cls}") != 1:
        sys.exit(f'could not register {cls} in {p}: the file changed shape')
open(p, 'w', encoding='utf-8').write(s)
EOF
}
register backbones_3d/__init__.py \
    sonar_sparse_middle:SonarSparseMiddle sonar_hybrid_middle:SonarHybridMiddle \
    ptv3_backbone:PTv3Backbone sst_backbone:SSTBackbone
register backbones_2d/map_to_bev/__init__.py voxel_column_max:VoxelColumnMaxScatter
# dense middle stages (docs/DENSE_PLAN.md)
register backbones_3d/__init__.py dense_mixer_middle:DenseMixerMiddle
register backbones_2d/map_to_bev/__init__.py dense_bev_passthrough:DenseBEVPassthrough
# 3D-head pipeline (docs/HEAD3D_PLAN.md): voxel means -> transformer encoder -> CenterHead3D
register backbones_3d/vfe/__init__.py voxel_mean_vfe:VoxelMeanVFE
register backbones_2d/map_to_bev/__init__.py voxel_to_grid_3d:VoxelToGrid3D
register dense_heads/__init__.py center_head_3d:CenterHead3D
# LitePT, Sonata / Utonia (docs/HEAD3D_PLAN.md, pretrained encoders); imports its model only when built
register backbones_3d/__init__.py litept_backbone:LitePTBackbone sonata_backbone:SonataBackbone
# FSHNet port (overlay/pcdet/models/fshnet): ".fshnet.lazy" -> "from ..fshnet.lazy import". These
# factories import FSHNet's code only when an FSHNet model is built, so it cannot break other models.
register backbones_3d/__init__.py .fshnet.lazy:FSHNetDiver3D
register dense_heads/__init__.py .fshnet.lazy:SparseDynamicHead
register detectors/__init__.py .fshnet.lazy:FSHNetCenterPoint
# sonar + camera fusion (docs/FUSION.md); needs  pip install transformers  only when such a model is built
register detectors/__init__.py sonar_camera_fusion:SonarCameraFusion
echo "[3/5] registered: SonarCameraFusion, Diver3DDataset, SonarSparseMiddle, SonarHybridMiddle, PTv3Backbone, SSTBackbone, VoxelColumnMaxScatter, DenseMixerMiddle, DenseBEVPassthrough, VoxelMeanVFE, VoxelToGrid3D, CenterHead3D, LitePTBackbone, SonataBackbone, FSHNet (FSHNetDiver3D, SparseDynamicHead, FSHNetCenterPoint)"

# 3b. let train.py take the seed from $PCDET_SEED (default 666, OpenPCDet's fixed value),
#     so the same experiment can be repeated with a second seed
python3 - "$PCDET/tools/train.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
if 'PCDET_SEED' not in s:
    old1 = "common_utils.set_random_seed(666 + cfg.LOCAL_RANK)"
    old2 = "seed=666 if args.fix_random_seed else None"
    if s.count(old1) != 1 or s.count(old2) != 1:
        sys.exit('could not patch the seed: OpenPCDet tools/train.py changed shape')
    s = s.replace(old1, "common_utils.set_random_seed(int(os.environ.get('PCDET_SEED', 666)) + cfg.LOCAL_RANK)")
    s = s.replace(old2, "seed=int(os.environ.get('PCDET_SEED', 666)) if args.fix_random_seed else None")
    open(p, 'w', encoding='utf-8').write(s)
EOF
echo "[3b]  train.py seed now read from \$PCDET_SEED (default 666)"

# 3c. DSVT's attention pooling builds an all-zero *int* padding mask; PyTorch >= 2.x only
#     accepts bool/float masks. Older PyTorch silently converted it to bool, so .bool() is the
#     same behaviour (all False = "nothing is padding").
DSVT_PY="$PCDET/pcdet/models/backbones_3d/dsvt.py"
OLD_MASK='key_padding_mask = torch.zeros((pooled_voxel_num, pool_volume)).to(prepool_features.device).int()'
if grep -qF "$OLD_MASK" "$DSVT_PY"; then
    sed -i 's/(pooled_voxel_num, pool_volume)).to(prepool_features.device).int()/(pooled_voxel_num, pool_volume)).to(prepool_features.device).bool()/' "$DSVT_PY"
fi
grep -qF '(pooled_voxel_num, pool_volume)).to(prepool_features.device).bool()' "$DSVT_PY" \
    || { echo "could not patch the DSVT pooling mask: dsvt.py changed shape"; exit 1; }
echo "[3c]  DSVT pooling mask is now bool (PyTorch 2.x)"

# 3d. PyTorch >= 2.6 loads checkpoints with weights_only=True by default, which rejects the
#     numpy values OpenPCDet stores in them, so evaluation and resuming crash. These are
#     checkpoints our own runs write, so load them the pre-2.6 way (weights_only=False).
TEMPLATE_PY="$PCDET/pcdet/models/detectors/detector3d_template.py"
sed -i 's/map_location=loc_type)/map_location=loc_type, weights_only=False)/' "$TEMPLATE_PY"
[[ $(grep -c 'map_location=loc_type, weights_only=False)' "$TEMPLATE_PY") -eq 4 && \
   $(grep -c 'map_location=loc_type)' "$TEMPLATE_PY") -eq 0 ]] \
    || { echo "could not patch checkpoint loading: detector3d_template.py changed shape"; exit 1; }
echo "[3d]  checkpoints load with weights_only=False (PyTorch 2.6+)"

# 3e. optional early stop: with $PCDET_STOP_EPOCH=N, train.py trains only the first N epochs of the
#     normal NUM_EPOCHS schedule (same learning-rate curve; it just stops). Epochs 1..N are then
#     identical to a full run with the same seed. Unset = unchanged behaviour.
python3 - "$PCDET/tools/train.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
if 'PCDET_STOP_EPOCH' not in s:
    old = "        total_epochs=args.epochs,\n        start_iter=it,"
    if s.count(old) != 1:
        sys.exit('could not patch the early stop: OpenPCDet tools/train.py changed shape')
    s = s.replace(old, "        total_epochs=min(args.epochs, int(os.environ.get('PCDET_STOP_EPOCH', args.epochs))),\n"
                       "        start_iter=it,")
    open(p, 'w', encoding='utf-8').write(s)
EOF
echo "[3e]  train.py stops early if \$PCDET_STOP_EPOCH is set (same LR schedule)"

# 3f. smaller checkpoints: after each epoch is saved, the previous checkpoint loses its optimizer state
#     (only resuming needs it, and resuming uses the newest). See overlay/tools/train_utils/ckpt_slim.py.
#     PCDET_SLIM_CKPTS=0 turns it off.
python3 - "$PCDET/tools/train_utils/train_utils.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
if 'slim_previous' not in s:
    old = "        torch.save(state, filename, _use_new_zipfile_serialization=False)\n    else:\n        torch.save(state, filename)\n"
    if s.count(old) != 1:
        sys.exit('could not patch checkpoint slimming: OpenPCDet train_utils.py changed shape')
    s = s.replace(old, old + "\n    from .ckpt_slim import slim_previous   # diver3d-sva: drop the optimizer from the previous checkpoint\n"
                             "    if 'checkpoint_epoch_' in os.path.basename(filename):\n"
                             "        slim_previous(filename)\n")
    open(p, 'w', encoding='utf-8').write(s)
EOF
echo "[3f]  older checkpoints keep only the weights (optimizer state only in the newest)"

# 3g. optional: keep training frames that have no diver. OpenPCDet replaces such a frame by a random
#     other one, so the model never sees a whole frame where the answer is "nothing here" (~26% of
#     Diver3D). DATA_CONFIG.KEEP_EMPTY_FRAMES: True keeps them; unset = unchanged behaviour.
python3 - "$PCDET/pcdet/datasets/dataset.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
if 'KEEP_EMPTY_FRAMES' not in s:
    old = "        if self.training and len(data_dict['gt_boxes']) == 0:\n"
    if s.count(old) != 1:
        sys.exit('could not patch empty frames: OpenPCDet pcdet/datasets/dataset.py changed shape')
    s = s.replace(old, "        if self.training and len(data_dict['gt_boxes']) == 0 \\\n"
                       "                and not self.dataset_cfg.get('KEEP_EMPTY_FRAMES', False):\n")
    open(p, 'w', encoding='utf-8').write(s)
EOF
echo "[3g]  empty training frames are kept if DATA_CONFIG.KEEP_EMPTY_FRAMES is True"

# 3h. optional weight EMA: OPTIMIZATION.EMA_DECAY > 0 keeps a moving average of the weights; the
#     checkpoints' model_state is then the average (so evaluation scores it), the raw weights go to
#     model_state_raw for resuming. Unset = unchanged behaviour. See overlay/tools/train_utils/ckpt_ema.py.
python3 - "$PCDET/tools/train_utils/train_utils.py" "$PCDET/pcdet/models/detectors/detector3d_template.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
if 'ema_update' not in s:
    edits = [
        ("from pcdet.utils import common_utils, commu_utils\n",
         "from pcdet.utils import common_utils, commu_utils\n"
         "from .ckpt_ema import update as ema_update, wrap_state as ema_wrap_state   # diver3d-sva: weight EMA\n"),
        ("        scaler.step(optimizer)\n        scaler.update()\n",
         "        scaler.step(optimizer)\n        scaler.update()\n"
         "        ema_update(model, optim_cfg.get('EMA_DECAY', 0))\n"),
        ("    return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state, 'version': version}\n",
         "    return ema_wrap_state(model, {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state, 'version': version})\n"),
    ]
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit('could not patch weight EMA: OpenPCDet train_utils.py changed shape')
        s = s.replace(old, new)
    open(p, 'w', encoding='utf-8').write(s)
p = sys.argv[2]
s = open(p, encoding='utf-8').read()
if 'model_state_raw' not in s:
    old = "        self._load_state_dict(checkpoint['model_state'], strict=True)\n\n        if optimizer is not None:\n"
    if s.count(old) != 1:
        sys.exit('could not patch EMA resume: OpenPCDet detector3d_template.py changed shape')
    s = s.replace(old,
        "        if checkpoint.get('model_state_raw') is not None:   # diver3d-sva: EMA run, resume raw weights + EMA\n"
        "            self._load_state_dict(checkpoint['model_state_raw'], strict=True)\n"
        "            dev = next(self.parameters()).device\n"
        "            self._ema_state = {k: v.to(dev).clone() for k, v in checkpoint['model_state'].items()}\n"
        "            self._ema_updates = checkpoint.get('ema_updates', 0)\n"
        "        else:\n"
        "            self._load_state_dict(checkpoint['model_state'], strict=True)\n"
        "\n        if optimizer is not None:\n")
    open(p, 'w', encoding='utf-8').write(s)
EOF
echo "[3h]  weight EMA if OPTIMIZATION.EMA_DECAY > 0 (checkpoints then hold the EMA weights)"

# 4. numpy >= 1.24 compatibility (np.int32 / np.float32 are untouched)
# (on a rerun nothing matches any more; grep then exits 1, which must not stop the script)
{ grep -rlE 'np\.(int|float)\b' "$PCDET/pcdet" --include='*.py' || true; } \
    | xargs -r sed -i -E 's/np\.int\b/int/g; s/np\.float\b/float/g'
echo "[4/5] np.int / np.float replaced"

# 5. data link (configs use DATA_PATH: ../data/diver3d, relative to tools/)
mkdir -p "$PCDET/data"
ln -sfn "$DATA_ROOT" "$PCDET/data/diver3d"
echo "[5/5] data: $PCDET/data/diver3d -> $DATA_ROOT"

echo
echo "Done. Next, inside the conda env:  cd $PCDET && pip install --no-build-isolation -e ."
