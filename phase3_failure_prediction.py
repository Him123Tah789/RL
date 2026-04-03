"""
PHASE 3: FAILURE PREDICTION MODEL — Learn P(failure | state, action)
Trains a RandomForest to predict failure probability from state-action pairs.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

print("=" * 60)
print("PHASE 3: FAILURE PREDICTION MODEL")
print("=" * 60)

# ── Step 1: Load and prepare data ───────────────────────────
csv_path = "rl_dataset.csv"
df = pd.read_csv(csv_path)
print(f"\n[1] Loaded dataset: {len(df)} rows")

# Features: current state + action
feature_cols = ["cart_pos", "cart_vel", "pole_angle", "pole_ang_vel", "action"]
X = df[feature_cols].values
y = df["failure"].values

print(f"    Features       : {feature_cols}")
print(f"    Failure count  : {y.sum()}")
print(f"    Non-failure    : {(~y.astype(bool)).sum()}")
print(f"    Failure rate   : {y.mean() * 100:.2f}%")

# ── Step 2: Train/test split ────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[2] Split: {len(X_train)} train / {len(X_test)} test")

# ── Step 3: Train Random Forest ─────────────────────────────
print("\n[3] Training RandomForestClassifier...")
model_fail = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced",  # Handle class imbalance
    n_jobs=-1
)
model_fail.fit(X_train, y_train)

# ── Step 4: Evaluate ────────────────────────────────────────
y_pred = model_fail.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[4] Evaluation Results")
print(f"    Accuracy: {accuracy:.4f}")
print(f"\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Safe", "Failure"]))

# Feature importances
importances = model_fail.feature_importances_
print("    Feature Importances:")
for name, imp in sorted(zip(feature_cols, importances), key=lambda x: -x[1]):
    bar = "#" * int(imp * 40)
    print(f"      {name:20s} {imp:.4f} {bar}")

# ── Step 5: Test predictions on sample ──────────────────────
print(f"\n[5] Sample predictions (first 10 test rows):")
sample_pred = model_fail.predict(X_test[:10])
sample_prob = model_fail.predict_proba(X_test[:10])[:, 1]  # P(failure)
for i in range(10):
    print(f"    Row {i}: pred={sample_pred[i]}, P(failure)={sample_prob[i]:.4f}, actual={y_test[i]}")

# ── Step 5b: Verify predict_proba output (critical for Phase 4) ──
print(f"\n[5b] Verifying predict_proba() output:")
proba_check = model_fail.predict_proba(X_test[:5])
print(f"     Shape: {proba_check.shape}")
print(f"     Columns: [P(safe), P(failure)]")
for i in range(5):
    print(f"     Row {i}: P(safe)={proba_check[i][0]:.4f}, P(failure)={proba_check[i][1]:.4f}")
print(f"     predict_proba confirmed working -- Phase 4 compatible")

# ── Step 6: Save model ──────────────────────────────────────
model_save_path = "failure_predictor.joblib"
joblib.dump(model_fail, model_save_path)
print(f"\n[6] Model saved to: {model_save_path}")

print("\n" + "=" * 60)
print("[OK] PHASE 3 COMPLETE -- Failure prediction model trained!")
print("=" * 60)
