"""Frozen sonar detector (Utonia-small + CenterHead3D) + trainable photo stage (docs/FUSION.md).

The sonar modules keep the names they have in CenterPoint, so a trained sonar checkpoint loads with
    train.py --pretrained_model <checkpoint_epoch_12.pth>
They stay in test mode with fixed weights; only model.FUSION learns.

Without sonar modules in the config (fusion_boxes_*.yaml) the boxes come from the dataset (DATA_CONFIG.PROPOSALS).
"""
import torch

from ..fusion import ProposalImageFusion
from .centerpoint import CenterPoint


class SonarCameraFusion(CenterPoint):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        head = model_cfg.get('DENSE_HEAD', None)
        self.ready_made = head is None
        assert self.ready_made or head.get('SO3', False), 'fusion expects the 6D head (DENSE_HEAD.SO3: True)'
        assert self.ready_made == (getattr(dataset, 'proposals', None) is not None), 'PROPOSALS and a sonar model exclude each other'
        for p in self.parameters():
            p.requires_grad_(False)
        self.fusion = ProposalImageFusion(model_cfg.FUSION, input_channels=0 if self.ready_made else model_cfg.MAP_TO_BEV.NUM_FEATURES,
                                          point_cloud_range=dataset.point_cloud_range)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for m in getattr(self, 'module_list', []):         # sonar: fixed BatchNorm statistics, and the head gives boxes
            m.eval()
        return self

    @staticmethod
    def to_box_dicts(proposals):
        """(B, N, 16) -> what CenterHead3D gives: 7 (only the centre is filled) | l, w, h | R; score; label."""
        out = []
        for p in proposals:
            p = p[p[:, 15] > 0]
            out.append({'pred_boxes': torch.cat([p[:, :3], p.new_zeros(len(p), 4), p[:, 3:15]], 1), 'pred_scores': p[:, 15],
                        'pred_labels': torch.ones(len(p), dtype=torch.long, device=p.device)})
        return out

    def forward(self, batch_dict):
        with torch.no_grad():
            for m in self.module_list:
                batch_dict = m(batch_dict)
        if self.ready_made:
            batch_dict['final_box_dicts'] = self.to_box_dicts(batch_dict['proposals'])
        batch_dict = self.fusion(batch_dict)
        if self.training:
            loss, tb = self.fusion.get_loss()
            return {'loss': loss}, tb, {}
        return self.post_processing(batch_dict)
