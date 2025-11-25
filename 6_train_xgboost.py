# 6_train_xgboost.py
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import joblib
import os

X = np.load("features/X_final.npy")
y = np.load("features/y_final.npy")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = xgb.XGBClassifier(
    n_estimators=1000,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.8,
    tree_method='gpu_hist' if 'cuda' in str(xgb.__file__) else 'hist',
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

print("Training XGBoost on final features...")
clf.fit(X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=50,
        verbose=100)

pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)

print("\n" + "="*60)
print(f"FINAL ACCURACY: {acc*100:.3f}%")
print("="*60)
print(classification_report(y_test, pred, target_names=["Normal", "Kidney Stone"]))

# Save model
os.makedirs("models", exist_ok=True)
clf.save_model("models/xgb_final_model.json")
print("Model saved → models/xgb_final_model.json")