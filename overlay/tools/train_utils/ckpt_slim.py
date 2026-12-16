"""Keep the optimizer state only in the newest checkpoint of a run (saves disk space).

OpenPCDet writes every epoch's checkpoint with the full optimizer state (Adam: two extra copies of
every weight), so each file is ~3x the weights. Only resuming needs the optimizer, and resuming always
uses the newest checkpoint; evaluation (--num_epochs_to_eval) and our analysis read only model_state.
So once epoch N is saved, the optimizer state of the older checkpoints can go. For Sonata (108M params)
that is 1.3 GB -> 0.43 GB per epoch, ~16 GB -> ~6 GB for a 12-epoch run.

Each slimmed file keeps its original modification time, because OpenPCDet picks the checkpoint to
resume from by modification time. A slimmed file has optimizer_state = None, which OpenPCDet's loader
already accepts (it only restores the optimizer when one is stored).

Used two ways:
  * automatically: setup_openpcdet.sh patches train_utils.save_checkpoint to call slim_previous()
    after every save (turn off with PCDET_SLIM_CKPTS=0)
  * by hand, on runs that already have full checkpoints:
        python overlay/tools/train_utils/ckpt_slim.py <run dir or ckpt dir> [...]   # dry run
        python overlay/tools/train_utils/ckpt_slim.py --yes <run dir or ckpt dir> [...]
  * --all: also slim the newest checkpoint, but only in runs that have a FINISHED marker (a finished
    run is never resumed, so it needs no optimizer at all). train.sh does this when a run finishes.
    Every finished run under the output folder, e.g. to free disk:
        python overlay/tools/train_utils/ckpt_slim.py --all --yes third_party/OpenPCDet/output/diver3d_models/*/*
"""
import glob
import os
import sys

import torch


def _ckpts(ckpt_dir):
    files = glob.glob(os.path.join(ckpt_dir, 'checkpoint_epoch_*.pth'))
    return sorted(files, key=os.path.getmtime)


def slim_file(path):
    """Drop optimizer_state (and an EMA run's model_state_raw) from one checkpoint, keeping its mtime. Returns bytes saved (0 if none)."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ckpt, dict) or (ckpt.get('optimizer_state') is None and 'model_state_raw' not in ckpt):
        return 0
    before = os.path.getsize(path)
    st = os.stat(path)
    ckpt['optimizer_state'] = None
    ckpt.pop('model_state_raw', None)              # EMA runs: raw weights are only for resuming
    tmp = path + '.slim_tmp'
    torch.save(ckpt, tmp, _use_new_zipfile_serialization=False)
    os.replace(tmp, path)                                     # atomic: never a half-written checkpoint
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))       # resume order is by mtime: keep it
    return before - os.path.getsize(path)


def slim_previous(newest):
    """Called right after `newest` was saved: slim the checkpoint saved just before it."""
    if os.environ.get('PCDET_SLIM_CKPTS', '1') != '1':
        return
    files = [f for f in _ckpts(os.path.dirname(os.path.abspath(newest)))
             if os.path.abspath(f) != os.path.abspath(newest)]
    if files:
        try:
            slim_file(files[-1])
        except Exception as e:                               # never let disk housekeeping stop training
            print(f'ckpt_slim: could not slim {files[-1]}: {e}')


def main(argv):
    yes = '--yes' in argv
    slim_all = '--all' in argv
    dirs = [a for a in argv if a not in ('--yes', '--all')]
    if not dirs:
        print(__doc__)
        return 1
    total = 0
    for d in dirs:
        if not os.path.isdir(d):
            continue
        ckpt_dir = d if os.path.basename(os.path.normpath(d)) == 'ckpt' else os.path.join(d, 'ckpt')
        files = _ckpts(ckpt_dir)
        if not files:
            continue
        finished = os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), 'FINISHED'))
        # the newest keeps its optimizer (needed to resume), unless the run has finished and --all is given
        todo = files if (slim_all and finished) else files[:-1]
        for f in todo:
            if yes:
                try:
                    saved = slim_file(f)
                except Exception as e:                        # e.g. a file cut short by a full disk
                    print(f'SKIPPED {f}: cannot read it ({type(e).__name__}); check its size')
                    continue
                total += saved
                print(f'slimmed {f}: -{saved / 1e9:.2f} GB')
            else:
                print(f'would slim {f} ({os.path.getsize(f) / 1e9:.2f} GB now; nothing is freed if already slim)')
        if len(todo) < len(files):
            why = 'run not finished' if slim_all else 'newest'
            print(f'kept full ({why}): {files[-1]}')
    if yes:
        print(f'freed {total / 1e9:.2f} GB')
    else:
        print('dry run: add --yes to slim')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
