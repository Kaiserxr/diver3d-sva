import json
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import get_worker_info

from ..dataset import DatasetTemplate
from .camera import PhotoLoader, aug_to_raw
from .copy_paste import CopyPaste, small_tilt
from .proposals import Proposals, hold_out_tokens
from .diver3d_utils import (SO3_COLS, augment_so3_rows, balanced_frame_probs, posture_of, quat_to_rotmat, rotmat_to_quat,
                            so3_box_to_record, so3_gt_row, so3_to_yaw_box, yaw_box_to_record)


class Diver3DDataset(DatasetTemplate):
    """Diver3D sonar point clouds. GT SO(3) boxes are converted to enclosing yaw-only boxes,
    predictions are scored with the official tools/diver3d_eval.py."""

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training,
                         root_path=root_path, logger=logger)
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]
        self.src_features = self.dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list
        self.intensity_scale = self.dataset_cfg.get('INTENSITY_SCALE', 1.0)
        self.so3 = bool(self.dataset_cfg.get('SO3_BOXES', False))     # labels keep the full rotation
        if self.so3:
            self._check_so3_augmentations()

        self.gt_path = self.root_path / 'annotations' / f'gt_{self.split}.json'
        if self.gt_path.exists():
            with open(self.gt_path, encoding='utf-8') as fh:
                self.gt = json.load(fh)['results']
            self.tokens = sorted(self.gt)
        else:
            self.gt = None
            with open(self.root_path / 'annotations' / 'test_tokens.txt', encoding='utf-8') as fh:
                self.tokens = [ln.strip() for ln in fh if ln.strip()]

        # HOLD_OUT: leave one third of the train scenes out of training, see proposals.py
        hold = self.dataset_cfg.get('HOLD_OUT', 'none')
        self.tokens = hold_out_tokens(self.tokens, hold, self.split, training)

        # every k-th frame, for fast per-epoch checkpoint selection on val
        step = self.dataset_cfg.get('SUBSAMPLE', {}).get(self.mode, 1)
        self.tokens = self.tokens[::step]
        if self.logger is not None:
            self.logger.info(f'Diver3D {self.split} ({self.mode}): {len(self.tokens)} frames, group held out: {hold}')

        # BALANCE_POSTURE: an epoch has as many frames as before, but they are drawn at random so that upright,
        # tilted and flat divers are shown equally often (train has 23 / 16 / 61 %). Training only.
        self.frame_cdf = self._draw_rng = None
        if training and self.dataset_cfg.get('BALANCE_POSTURE', False):
            post = [[posture_of(b['quaternion']) for b in self.gt[t]] for t in self.tokens]
            probs = balanced_frame_probs(post)
            self.frame_cdf = np.cumsum(probs)
            if self.logger is not None:
                raw = np.bincount([p for f in post for p in f], minlength=3)
                new = np.array([sum(q * f.count(k) for q, f in zip(probs, post)) for k in range(3)])
                self.logger.info(f'BALANCE_POSTURE: upright / tilted / flat divers {np.round(raw / raw.sum(), 3)} -> '
                                 f'{np.round(new / new.sum(), 3)}; most repeated frame {probs.max() * len(probs):.1f}x per epoch')

        # COPY_PASTE: {MAX_DIVERS: 4, TILT_DEG: 3}: paste divers from other training frames (empty frames get some too,
        # so they are used), then tip the scene slightly. See copy_paste.py. Training only.
        self.paste, self.tilt_deg = None, 0.0
        cp = self.dataset_cfg.get('COPY_PASTE', None)
        if training and cp is not None:
            self.paste = CopyPaste(self.gt, self.tokens, self.get_points, self.dataset_cfg.POINT_CLOUD_RANGE, cp.MAX_DIVERS)
            self.tilt_deg = float(cp.TILT_DEG)
            if self.logger is not None:
                self.logger.info(f'COPY_PASTE: {len(self.paste.src)} source divers (upright / tilted / flat '
                                 f'{[len(i) for i in self.paste.by_posture]}), 1-{cp.MAX_DIVERS} divers per frame, tilt +-{cp.TILT_DEG} deg')

        # HISTORY: {BACK: [1, 2, 3, 4]}: earlier frames of the same recording, marked by the 5th number of each point (0 = now)
        h = self.dataset_cfg.get('HISTORY', None)
        self.back = [int(b) for b in h.BACK] if h is not None else []
        assert not self.back or (min(self.back) > 0 and list(self.src_features) == ['x', 'y', 'z', 'intensity', 'timestamp']), \
            'HISTORY looks back only, and needs timestamp in POINT_FEATURE_ENCODING'

        # CAMERA: also load the photo taken with each sonar frame (research only, see camera.py)
        cam = self.dataset_cfg.get('CAMERA', None)
        self.photos = PhotoLoader(cam, training) if cam is not None else None
        if self.photos is not None:
            assert self.paste is None, 'CAMERA and COPY_PASTE exclude each other: pasted divers are not in the photo'
            if self.logger is not None:
                self.logger.info(f'CAMERA: mode {self.photos.mode}, {len(self.photos.scenes)} photo scenes, drop {self.photos.drop}')

        # PROPOSALS: boxes of a sonar model, made beforehand (see proposals.py)
        pr = self.dataset_cfg.get('PROPOSALS', None)
        self.proposals = Proposals(pr[self.mode], self.tokens) if pr is not None else None
        assert self.proposals is None or self.photos is not None, 'PROPOSALS needs CAMERA (MODE: none for no photo)'

    def _check_so3_augmentations(self):
        """augment_so3_rows only knows: mirror along x, then yaw rotation, then translation."""
        allowed = ['random_world_flip', 'random_world_rotation', 'random_world_translation']
        aug = self.dataset_cfg.get('DATA_AUGMENTOR', None)
        cfgs = [] if aug is None else [a for a in aug.AUG_CONFIG_LIST if a.NAME not in aug.DISABLE_AUG_LIST]
        names = [a.NAME for a in cfgs]
        assert all(n in allowed for n in names) and names == sorted(set(names), key=allowed.index), \
            f'SO3_BOXES supports {allowed}, once each and in this order; got {names}'
        for a in cfgs:
            if a.NAME == 'random_world_flip':
                assert list(a.ALONG_AXIS_LIST) == ['x'], 'SO3_BOXES supports the flip along x only'

    def _draw_frame(self):
        """Random frame index from the balanced distribution. OpenPCDet seeds np.random the same way in every
        epoch, which would repeat the same frames, so this uses PyTorch's own worker seed (new every epoch)."""
        return min(int(np.searchsorted(self.frame_cdf, self._rng().random(), side='right')), len(self.tokens) - 1)

    def _rng(self):
        if self._draw_rng is None:
            info = get_worker_info()
            self._draw_rng = np.random.default_rng(np.random.randint(2 ** 31) if info is None else info.seed)
        return self._draw_rng

    def get_past(self, token):
        """[(frames back, points)]; before the start of a recording its first frame is used."""
        scene, frame = token.split('/')
        return [(b, self.get_points(f'{scene}/{max(int(frame) - b, 0):06d}')) for b in self.back]

    @staticmethod
    def stack(points, past):
        for n, (_, p) in enumerate(past):
            p[:, 4] = n + 1
        return np.concatenate([points, *(p for _, p in past)]) if past else points

    def _paste(self, points, boxes, past=()):
        """Copy-paste and tilt on the raw labels -> points, [(centre, dimensions, quaternion)]."""
        C = np.array([b['center'] for b in boxes], float).reshape(-1, 3)
        D = np.array([b['dimensions'] for b in boxes], float).reshape(-1, 3)
        R = np.array([quat_to_rotmat(b['quaternion']) for b in boxes]).reshape(-1, 3, 3)
        past = list(past)
        points, C, D, R = self.paste(points, C, D, R, self._rng(), past=past)
        points = self.stack(points, past)
        points, C, R = small_tilt(points, C, R, self._rng(), self.tilt_deg)
        return points, [(c, d, rotmat_to_quat(r)) for c, d, r in zip(C, D, R)]

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.tokens) * self.total_epochs
        return len(self.tokens)

    def get_points(self, token):
        scene, frame = token.split('/')
        path = self.root_path / 'scenes' / scene / 'sonar' / f'frame_{frame}.bin'
        pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
        pts[:, 3] *= self.intensity_scale
        if 'timestamp' in self.src_features:          # nuScenes-pretrained models: single sweep
            pts = np.hstack([pts, np.zeros((len(pts), 1), dtype=np.float32)])
        return pts

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.tokens)
        if self.frame_cdf is not None:
            index = self._draw_frame()
        token = self.tokens[index]
        input_dict, past = {'points': self.get_points(token), 'frame_id': token}, self.get_past(token)
        if self.paste is None or self.gt is None:
            input_dict['points'] = self.stack(input_dict['points'], past)
        if self.gt is not None:
            make = so3_gt_row if self.so3 else so3_to_yaw_box
            labels = [(b['center'], b['dimensions'], b['quaternion']) for b in self.gt[token]]
            if self.paste is not None:
                input_dict['points'], labels = self._paste(input_dict['points'], self.gt[token], past)
            boxes = [make(*b) for b in labels]
            input_dict['gt_boxes'] = np.array(boxes, dtype=np.float32).reshape(-1, SO3_COLS if self.so3 else 7)
            input_dict['gt_names'] = np.array([self.class_names[0]] * len(boxes))
        out = self.prepare_data(data_dict=input_dict)
        # not twice: a frame that prepare_data replaced has been through here already, with its own token and flip
        if self.photos is not None and 'aug_to_raw' not in out:
            out['aug_to_raw'] = aug_to_raw(bool(out.get('flip_x', False)), float(out.get('noise_rot', 0.0)), out.get('noise_translate', np.zeros(3)))
            out['photo'], out['photo_ok'] = self.photos(out['frame_id'], self.tokens, self._rng())
            out['sonar_to_camera'] = self.photos.calib[out['frame_id'].split('/')[0]]     # an unknown scene is an error, never a guess
            if self.proposals is not None:
                out['proposals'] = self.proposals(out['frame_id'], np.linalg.inv(out['aug_to_raw'].astype(np.float64)))
        if self.so3 and 'gt_boxes' in out:
            # pop, so a frame that prepare_data replaced (through another __getitem__) is not augmented twice
            augment_so3_rows(out['gt_boxes'], flip=bool(out.pop('flip_x', False)), rot=float(out.pop('noise_rot', 0.0)))
        return out

    def evaluation(self, det_annos, class_names, **kwargs):
        results = {}
        for anno in det_annos:
            order = np.argsort(-anno['score'])[:100]
            record = so3_box_to_record if anno['boxes_lidar'].shape[1] > 7 else yaw_box_to_record
            results[anno['frame_id']] = [record(anno['boxes_lidar'][k], anno['score'][k]) for k in order]
        output_path = Path(kwargs.get('output_path', '.'))
        output_path.mkdir(parents=True, exist_ok=True)
        pred_file = output_path / f'diver3d_{self.split}_pred.json'
        with open(pred_file, 'w', encoding='utf-8') as fh:
            json.dump({'results': results}, fh)
        if self.gt is None:
            return f'Saved test predictions to {pred_file}', {}

        sys.path.insert(0, str(self.root_path / 'tools'))
        import diver3d_eval
        gt = diver3d_eval.load_boxes(str(self.gt_path), require_score=False, max_file_mb=0)
        gt = {t: gt[t] for t in results}              # score only the evaluated (sub)set
        pred = diver3d_eval.load_boxes(str(pred_file), require_score=True, max_file_mb=0)
        res = diver3d_eval.evaluate(gt, pred, verbose=False)

        keys = ['SDS', 'mAP3D', 'AP3D@0.30', 'AP3D@0.35', 'AP3D@0.40', 'AP3D@0.50', 'APBEV@0.35',
                'TP_IoU_3D', 'ATE_m', 'ASE', 'AOE_deg', 'AOE3D_deg', 'TILT_deg']
        result_str = '\n' + '\n'.join(f'  {k:<11} {res[k]:.4f}' for k in keys)
        result_str += (f"\n  ({res['_meta']['num_true_positives']} TPs / "
                       f"{res['_meta']['num_gt_boxes']} GT, {len(results)} frames)")
        return result_str, {f'diver3d/{k}': float(res[k]) for k in keys}
