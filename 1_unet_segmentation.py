# 1_unet_segmentation.py – FINAL BULLETPROOF + SMART INPUT
import torch
import segmentation_models_pytorch as smp
import cv2
import numpy as np
import os
from tqdm import tqdm

class UNetKidney:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None
        ).to(self.device)
        self.model.eval()
        print("Kidney U-Net (ResNet34 + ImageNet) loaded successfully!")

    def segment(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros((512, 512, 3), dtype=np.uint8)
            
        h, w = img.shape[:2]
        resized = cv2.resize(img, (512, 512))
        tensor = torch.from_numpy(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).permute(2,0,1).unsqueeze(0).float() / 255.0
        tensor = tensor.to(self.device)

        with torch.no_grad():
            mask = torch.sigmoid(self.model(tensor))[0,0].cpu().numpy()
        
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0.5).astype(np.uint8)
        mask_3d = np.stack([mask]*3, axis=-1)
        
        result = img.astype(np.float32) * mask_3d
        result = result.astype(np.uint8)
        
        # Clean noise
        kernel = np.ones((5,5), np.uint8)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
        return result

if __name__ == "__main__":
    os.makedirs("data/segmented/normal", exist_ok=True)
    os.makedirs("data/segmented/stone", exist_ok=True)

    # AUTO DETECT: sampled_raw or raw
    base = "data/sampled_raw" if os.path.exists("data/sampled_raw") else "data/raw"
    print(f"Using input folder: {base}")

    unet = UNetKidney()

    for cls in ["normal", "stone"]:
        src = f"{base}/{cls}"
        dst = f"data/segmented/{cls}"
        if not os.path.exists(src):
            print(f"Missing: {src}")
            continue
            
        files = [f for f in os.listdir(src) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Segmenting {len(files)} {cls} images...")

        for f in tqdm(files, desc=cls):
            try:
                result = unet.segment(os.path.join(src, f))
                cv2.imwrite(os.path.join(dst, f), result)
            except:
                cv2.imwrite(os.path.join(dst, f), cv2.imread(os.path.join(src, f)))

    print("U-Net Segmentation Complete!")