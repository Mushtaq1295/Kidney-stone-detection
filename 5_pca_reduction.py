# 5_pca_reduction.py
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs("features", exist_ok=True)

X = np.load("features/X_ensemble.npy")
y = np.load("features/y.npy")

print(f"Original feature dimension: {X.shape[1]}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Keep 99.9% variance → ~500 components
pca = PCA(n_components=500, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"Reduced to: {X_pca.shape[1]} dimensions")
print(f"Explained variance: {pca.explained_variance_ratio_.sum():.4f}")

np.save("features/X_final.npy", X_pca)
np.save("features/y_final.npy", y)
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(pca, "models/pca.pkl")
print("PCA + Scaler saved!")