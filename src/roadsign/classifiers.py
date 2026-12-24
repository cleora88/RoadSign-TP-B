"""Custom CNN, official ImageNet transfer model and shared preprocessing."""
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class SignCNN(nn.Module):
    def __init__(self, dropout=.3):
        super().__init__()
        blocks = []
        channels = [3, 32, 64, 128]
        for a, b in zip(channels, channels[1:]):
            blocks.extend([nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
                           nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                  nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 43))

    def forward(self, x):
        return self.head(self.features(x))


def make_classifier(kind='scratch', dropout=.3, pretrained=False):
    if kind == 'scratch':
        return SignCNN(dropout)
    if kind != 'mobilenet':
        raise ValueError(kind)
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None,
                               progress=True)
    model.classifier[2].p = dropout
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 43)
    return model


def preprocess(x, augment=False):
    x = x.float()/255
    if augment:
        n = len(x)
        angle = (torch.rand(n, device=x.device)*2-1)*.14
        scale = .9 + torch.rand(n, device=x.device)*.2
        theta = torch.zeros(n, 2, 3, device=x.device)
        theta[:, 0, 0] = angle.cos()*scale
        theta[:, 1, 1] = angle.cos()*scale
        theta[:, 0, 1] = -angle.sin()*scale
        theta[:, 1, 0] = angle.sin()*scale
        theta[:, :, 2] = (torch.rand(n, 2, device=x.device)*2-1)*.08
        grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
        x = nn.functional.grid_sample(x, grid, padding_mode='border', align_corners=False)
        x = (x*(.85+torch.rand(n, 1, 1, 1, device=x.device)*.3)).clamp(0, 1)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x-mean)/std


def manual_layers():
    rows = []
    side, channels = 64, 3
    for output in (32, 64, 128):
        rows += [{'layer': f'Conv {channels}->{output}, k3 s1 p1, no bias',
                  'shape': [output, side, side], 'parameters': channels*output*3*3},
                 {'layer': 'BatchNorm + ReLU', 'shape': [output, side, side], 'parameters': 2*output},
                 {'layer': 'MaxPool k2 s2', 'shape': [output, side//2, side//2], 'parameters': 0}]
        side //= 2
        channels = output
    rows += [{'layer': 'AdaptiveAvgPool 4x4 + flatten', 'shape': [2048], 'parameters': 0},
             {'layer': 'Linear + ReLU + Dropout', 'shape': [128], 'parameters': 2048*128+128},
             {'layer': 'Linear logits', 'shape': [43], 'parameters': 128*43+43}]
    return rows
