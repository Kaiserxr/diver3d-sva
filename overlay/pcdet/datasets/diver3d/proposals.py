"""Ready-made sonar boxes for the fusion stage (docs/FUSION.md, "Honest training boxes").

The sonar model is right on 98% of the divers in its own training frames but on 75% in val. A fusion stage trained on
such boxes learns to ignore the photo. So the 21 train scenes are cut into three groups; three sonar models are
trained, each without one group, and every group gets its boxes from the model that never saw it.

DATA_CONFIG.HOLD_OUT: A | B | C     training: leave this group out.  Testing on the train split: only this group.
DATA_CONFIG.PROPOSALS: {train: file, test: file}   the boxes, in the submission format (scripts/queue_folds.sh makes them)
"""
import json

import numpy as np

from .diver3d_utils import quat_to_rotmat

# about a third of the frames and of the upright / tilted / flat divers each (32-35%)
GROUPS = {
    'A': ['scene_0067', 'scene_0074', 'scene_0077', 'scene_0078', 'scene_0089', 'scene_0091', 'scene_0092'],
    'B': ['scene_0009', 'scene_0022', 'scene_0044', 'scene_0063', 'scene_0072', 'scene_0079', 'scene_0081'],
    'C': ['scene_0035', 'scene_0036', 'scene_0050', 'scene_0055', 'scene_0065', 'scene_0088', 'scene_0093'],
}
COLS = 16                                 # centre 3 | l, w, h | R row-major 9 | score


def hold_out_tokens(tokens, group, split, training):
    """Frames to use when GROUP is held out. Only the train split has groups."""
    if group in (None, 'none'):
        return tokens
    assert group in GROUPS, f'HOLD_OUT must be none, A, B or C, not {group}'
    scenes = {t.split('/')[0] for t in tokens}
    if split != 'train':
        assert not training
        return tokens                     # val is scored as usual
    assert scenes == set(sum(GROUPS.values(), [])), 'the groups do not match the train split'
    out = set(GROUPS[group])
    return [t for t in tokens if (t.split('/')[0] in out) != training]


class Proposals:
    def __init__(self, path, tokens, max_boxes=50):
        with open(path, encoding='utf-8') as f:
            self.boxes = json.load(f)['results']
        missing = [t for t in tokens if t not in self.boxes]
        assert not missing, f'{path}: no entry for {len(missing)} frames, e.g. {missing[:2]}'
        self.n = max_boxes

    def __call__(self, token, raw_to_aug):
        """-> (n, 16), best score first, unused rows 0; moved by the frame's augmentation (4, 4)."""
        out = np.zeros((self.n, COLS), dtype=np.float32)
        A, t = raw_to_aug[:3, :3].astype(np.float64), raw_to_aug[:3, 3]
        for k, b in enumerate(sorted(self.boxes[token], key=lambda b: -b['score'])[:self.n]):
            R = quat_to_rotmat(b['quaternion'])
            ex, ez = A @ R[:, 0], A @ R[:, 2]
            R = np.stack([ex, np.cross(ez, ex), ez], 1)        # stays right-handed when the scene is mirrored
            out[k] = [*(A @ np.asarray(b['center']) + t), *b['dimensions'], *R.reshape(-1), b['score']]
        return out
