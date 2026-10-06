"""Matched v18.4 controls plus standard torchvision ImageNet-1K baselines."""
from __future__ import annotations
import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.models import resnet50, ResNet50_Weights, swin_t, Swin_T_Weights
from model_core import ConvNeXtEncoder, MultiTaskHeads, Letterbox, IMAGENET_MEAN, IMAGENET_STD

class Encoder(nn.Module):
    def __init__(self,name,pretrained,cbam=False):
        super().__init__()
        if name=='convnext_base':
            self.network=ConvNeXtEncoder(pretrained=pretrained,use_cbam=cbam)
            self.feature_dim=1024
        elif name=='resnet50':
            if cbam: raise ValueError('CBAM ablation is defined on ConvNeXt only')
            self.network=resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            self.feature_dim=self.network.fc.in_features
            self.network.fc=nn.Identity()
        elif name=='swin_t':
            if cbam: raise ValueError('CBAM ablation is defined on ConvNeXt only')
            self.network=swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
            self.feature_dim=self.network.head.in_features
            self.network.head=nn.Identity()
        else: raise ValueError(name)
    def forward(self,x): return self.network(x)

class Classifier(nn.Module):
    def __init__(self,method,pretrained=True):
        super().__init__()
        self.encoder=Encoder(method['backbone'],pretrained,method['cbam'])
        self.standard=method.get('standard_head',False)
        self.heads=nn.Linear(self.encoder.feature_dim,3) if self.standard else MultiTaskHeads(self.encoder.feature_dim)
        if not self.standard and not method['hierarchy']:
            # Keep original shared-head initialization, but disable unused auxiliary parameters.
            self.heads.chd_binary.requires_grad_(False)
            self.heads.simple_complex.requires_grad_(False)
    def forward(self,x):
        z=self.heads(self.encoder(x))
        return {'logits':z} if self.standard else z

def make_model(method,pretrained=True): return Classifier(method,pretrained)

def transform(size,train):
    ops=[]
    if train: ops.append(transforms.ColorJitter(brightness=.15,contrast=.15))
    ops.append(Letterbox(size))
    if train:
        ops += [transforms.RandomHorizontalFlip(p=0.),
                transforms.RandomAffine(degrees=8,translate=(.03,.03),scale=(.95,1.05),
                                        interpolation=InterpolationMode.BILINEAR,fill=0)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(IMAGENET_MEAN,IMAGENET_STD)])
