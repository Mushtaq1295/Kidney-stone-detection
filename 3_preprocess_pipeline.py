# 3_preprocess_pipeline.py – SMART RANDOM SAMPLING
import os
import shutil
import random

# CONFIG
TOTAL_IMAGES = 1200
NORMAL_N = 600
STONE_N = 600

# AUTO DETECT: Use GAN-augmented stone images if available
stone_source = "data/gan_augmented/stone" if os.path.exists("data/gan_augmented/stone") else "data/denoised/stone"
normal_source = "data/denoised/normal"

print(f"Using Normal: {normal_source}")
print(f"Using Stone : {stone_source} ← GAN BOOSTED!")

def create_sampled_dataset():
    print(f"Creating balanced dataset: {NORMAL_N} normal + {STONE_N} stone")

    # Clear old data
    for folder in ["sampled_raw", "segmented", "denoised", "augmented"]:
        if os.path.exists(f"data/{folder}"):
            shutil.rmtree(f"data/{folder}")

    os.makedirs("data/sampled_raw/normal", exist_ok=True)
    os.makedirs("data/sampled_raw/stone", exist_ok=True)

    # Sample normal
    all_normal = os.listdir("data/raw/normal")
    selected_normal = random.sample(all_normal, min(NORMAL_N, len(all_normal)))
    for f in selected_normal:
        shutil.copy2(f"data/raw/normal/{f}", "data/sampled_raw/normal/")

    # Sample stone
    all_stone = os.listdir("data/raw/stone")
    selected_stone = random.sample(all_stone, min(STONE_N, len(all_stone)))
    for f in selected_stone:
        shutil.copy2(f"data/raw/stone/{f}", "data/sampled_raw/stone/")

    print(f"Dataset ready: {len(selected_normal)} normal + {len(selected_stone)} stone")

if __name__ == "__main__":
    create_sampled_dataset()
    print("\nRunning full pipeline on 1200 images...")
    os.system("python 1_unet_segmentation.py")
    os.system("python 2_denoise_autoencoder.py")
    print("\nPreprocessing done! Now run:")
    print("   python 4_feature_extraction.py")
    print("   python 5_pca_reduction.py")
    print("   python 6_train_xgboost.py")
    print("   streamlit run gui_app.py")