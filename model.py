import torch
import torch.nn as nn
import torchvision.models as models

class FeatureExtractor3D(nn.Module):
    def __init__(self, out_dim=1024):
        super().__init__()
        self.backbone = models.video.r3d_18(weights=None)
        self.backbone.stem[0] = nn.Conv3d(
            1, 64, kernel_size=(3,7,7), stride=(1,2,2), padding=(1,3,3), bias=False
        )
        self.backbone.fc = nn.Identity()
        self.projection = nn.Linear(512, out_dim)
    def forward(self, x):
        x = self.backbone(x)
        x = self.projection(x)
        return x
