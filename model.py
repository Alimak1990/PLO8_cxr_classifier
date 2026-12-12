"""
PLO8: DenseNet-121 Multi-Label CXR Classifier & Dataset Definitions
"""

import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models, transforms

TARGET_CLASSES = ["Consolidation_Pneumonia", "Effusion", "Nodule_Mass"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(img_size: int = 224):
    """
    Radiologically valid data augmentation:
    - Mild rotation (+/-10 deg), small translation/scale, subtle brightness/contrast jitter.
    - Explicitly NO horizontal or vertical flips to preserve cardiac situs and laterality markers.
    """
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.92, 1.08)),
        transforms.ColorJitter(brightness=0.12, contrast=0.12),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


class CXRDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        y = torch.tensor(
            [row[c] for c in TARGET_CLASSES],
            dtype=torch.float32,
        )
        return img, y, str(row["image_id"])


class DenseNet121CXR(nn.Module):
    """ImageNet-pretrained DenseNet-121 fine-tuned for 3-class multi-label CXR detection."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet121(weights=weights)
        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self.model = backbone

    def forward(self, x):
        return self.model(x)
