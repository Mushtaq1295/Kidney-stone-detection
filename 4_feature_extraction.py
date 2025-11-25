# 4_feature_extraction.py – FINAL VERSION (NO AUGMENTATION)

import torch
import timm
import numpy as np
import cv2
import os
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Final transform – NO RANDOM AUGMENTATION
transform = A.Compose([
    A.Resize(384, 384),  # Required for Swin-Base
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

class FeatureDataset(Dataset):
    def __init__(self, root_dir="data/denoised"):
        self.paths = []
        self.labels = []

        for label, cls in enumerate(["normal", "stone"]):
            folder = os.path.join(root_dir, cls)
            if not os.path.exists(folder):
                print(f"Warning: {folder} not found!")
                continue

            for f in os.listdir(folder):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.paths.append(os.path.join(folder, f))
                    self.labels.append(label)

        print(f"Loaded {len(self.paths)} images")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=img)
        return augmented['image'], self.labels[idx]

if __name__ == '__main__':
    dataset = FeatureDataset("data/denoised")

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,     # Windows-safe
        pin_memory=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading pretrained models...")

    # SAME MODELS AS GUI
    models = [
        timm.create_model('efficientnet_b4', pretrained=True, num_classes=0),
        timm.create_model('convnext_base', pretrained=True, num_classes=0),
        timm.create_model('swin_base_patch4_window12_384', pretrained=True, num_classes=0),
    ]

    for m in models:
        m.eval().to(device)

    print("Starting feature extraction...")

    all_features = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader):
            imgs = imgs.to(device)

            batch_feats = []
            for model in models:
                feat = model(imgs)

                if feat.dim() == 4:
                    feat = torch.nn.functional.adaptive_avg_pool2d(feat, 1).flatten(1)
                elif feat.dim() == 3:
                    feat = feat.mean(dim=1)

                batch_feats.append(feat)

            combined = torch.cat(batch_feats, dim=1)
            all_features.append(combined.cpu().numpy())
            all_labels.extend(labels.tolist())

    X = np.vstack(all_features)
    y = np.array(all_labels)

    os.makedirs("features", exist_ok=True)
    np.save("features/X_ensemble.npy", X)
    np.save("features/y.npy", y)

    print("\n====================================")
    print("FEATURE EXTRACTION DONE!")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print("Saved to features/")
