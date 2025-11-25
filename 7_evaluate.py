import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

X = np.load("features/X_final.npy")
y = np.load("features/y_final.npy")

model = xgb.XGBClassifier()
model.load_model("models/xgb_final_model.json")

pred = model.predict(X)
prob = model.predict_proba(X)[:, 1]

print("\nFINAL EVALUATION ON FULL DATA")
print(f"Accuracy : {np.mean(pred == y)*100:.3f}%")
print(f"AUC      : {roc_auc_score(y, prob):.4f}")

# Ensure results/ folder exists
os.makedirs("results", exist_ok=True)

cm = confusion_matrix(y, pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Stone'], yticklabels=['Normal', 'Stone'])
plt.title("Confusion Matrix - Kidney Stone Detection")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.show()
