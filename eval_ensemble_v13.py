import sys
import os
import torch
import warnings
warnings.filterwarnings("ignore")

# 加载路径和模型
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from main import HeartUltrasound3ClassDataset, get_transforms
from train_heart_sci_level_v13 import evaluate_model_tta, patient_level_with_strategy, print_metrics, print_patient_metrics, get_ensemble_probs_tta
from mmseg.models.backbones.resnet import ResNetV1c
from torchvision.models.convnext import convnext_base
import torch.nn as nn

# Fake minimal classes to build models exactly as in original script
class ResNet50_V12(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        import torchvision.models as models
        self.backbone = models.resnet50(pretrained=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
    def forward(self, x):
        return self.backbone(x)

class ConvNeXt_V12(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        import torchvision.models as models
        self.backbone = models.convnext_base(pretrained=False)
        self.backbone.classifier[2] = nn.Linear(1024, num_classes)
    def forward(self, x):
        return self.backbone(x)

import timm
class EfficientNetV2Model(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=num_classes)
    def forward(self, x):
        return self.backbone(x)

def load_v12_model(model_cls, pth, device):
    m = model_cls(num_classes=3).to(device)
    state = torch.load(pth, map_location=device)
    if "model_state_dict" in state: state = state["model_state_dict"]
    m.load_state_dict(state, strict=False)
    m.eval()
    return m

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

models_to_eval = []
names = []

# ConvNeXt Base
p = "USFM-master/checkpoints/heart_3class_v12_retrain_20260526_220223/convnext_base_best.pth"
if os.path.exists(p):
    models_to_eval.append(load_v12_model(ConvNeXt_V12, p, device))
    names.append("ConvNeXt-Base")

# EffNetV2
for s in [42, 2026]:
    p = f"USFM-master/checkpoints/heart_3class_v13_clean_20260611_205410/effv2s_seed{s}_best.pth"
    if os.path.exists(p):
        models_to_eval.append(load_v12_model(EfficientNetV2Model, p, device))
        names.append(f"EffNetV2-S_seed{s}")

print(f"Loaded {len(models_to_eval)} models for clean ensemble: {names}")

data_dir = "USFM-master/datasets/heart_split 2"
test_transform = get_transforms(448, is_train=False)
tta_transforms = [
    test_transform,
    get_transforms(448, is_train=False) 
]
from torch.utils.data import DataLoader
# ... Actually, the original train_heart_sci_level_v13 has everything we need. 
# Let's just import and run it with a mock config instead of redefining everything!
