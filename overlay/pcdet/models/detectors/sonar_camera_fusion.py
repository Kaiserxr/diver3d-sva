"""Frozen sonar detector (Utonia-small + CenterHead3D) + trainable photo stage (docs/FUSION.md).

The sonar modules keep the names they have in CenterPoint, so a trained sonar checkpoint loads with
    train.py --pretrained_model <checkpoint_epoch_12.pth>
They stay in test mode with fixed weights; only model.FUSION learns.
"""
import torch

from ..fusion import ProposalImageFusion
from .centerpoint import CenterPoint


class SonarCameraFusion(CenterPoint):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        assert model_cfg.DENSE_HEAD.get('SO3', False), 'fusion expects the 6D head (DENSE_HEAD.SO3: True)'
        for p in self.parameters():
            p.requires_grad_(False)
        self.fusion = ProposalImageFusion(model_cfg.FUSION, input_channels=model_cfg.MAP_TO_BEV.NUM_FEATURES,
                                          point_cloud_range=dataset.point_cloud_range)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for m in getattr(self, 'module_list', []):         # sonar: fixed BatchNorm statistics, and the head gives boxes
            m.eval()
        return self

    def forward(self, batch_dict):
        with torch.no_grad():
            for m in self.module_list:
                batch_dict = m(batch_dict)
        batch_dict = self.fusion(batch_dict)
        if self.training:
            loss, tb = self.fusion.get_loss()
            return {'loss': loss}, tb, {}
        return self.post_processing(batch_dict)
