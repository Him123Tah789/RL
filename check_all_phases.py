"""
CHECK ALL PHASES: Verify every phase completed successfully.
"""
import os
import sys

base = os.path.dirname(os.path.abspath(__file__))
results = []

# ===== PHASE 0: Setup =====
print("PHASE 0: SETUP")
try:
    import torch
    import gymnasium as gym
    env = gym.make("CartPole-v1")
    obs, _ = env.reset()
    env.close()
    gpu = torch.cuda.is_available()
    print(f"  PyTorch: OK (v{torch.__version__})")
    print(f"  GPU: {'YES - ' + torch.cuda.get_device_name(0) if gpu else 'NO (CPU mode)'}")
    print(f"  Gymnasium: OK (v{gym.__version__})")
    print(f"  CartPole obs: {obs}")
    results.append(("Phase 0: Setup", "PASS"))
except Exception as e:
    print(f"  ERROR: {e}")
    results.append(("Phase 0: Setup", f"FAIL - {e}"))

print()

# ===== PHASE 1: Baseline RL =====
print("PHASE 1: BASELINE RL")
model_file = os.path.join(base, "ppo_cartpole.zip")
try:
    from stable_baselines3 import PPO
    assert os.path.exists(model_file), f"Model file not found: {model_file}"
    size_kb = os.path.getsize(model_file) / 1024
    model = PPO.load(os.path.join(base, "ppo_cartpole"))
    
    # Quick eval
    env = gym.make("CartPole-v1")
    obs, _ = env.reset()
    total_r = 0
    for _ in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, done, trunc, _ = env.step(action)
        total_r += r
        if done or trunc:
            break
    env.close()
    
    print(f"  Model file: {model_file} ({size_kb:.0f} KB)")
    print(f"  Model loads: OK")
    print(f"  Quick eval reward: {total_r}")
    results.append(("Phase 1: Baseline RL", "PASS"))
except Exception as e:
    print(f"  ERROR: {e}")
    results.append(("Phase 1: Baseline RL", f"FAIL - {e}"))

print()

# ===== PHASE 2: Failure Logging =====
print("PHASE 2: FAILURE LOGGING")
csv_file = os.path.join(base, "rl_dataset.csv")
try:
    import pandas as pd
    assert os.path.exists(csv_file), f"Dataset not found: {csv_file}"
    df = pd.read_csv(csv_file)
    size_kb = os.path.getsize(csv_file) / 1024
    
    expected_cols = ["cart_pos", "cart_vel", "pole_angle", "pole_ang_vel",
                     "action", "reward", "next_cart_pos", "next_cart_vel",
                     "next_pole_angle", "next_pole_ang_vel", "failure"]
    
    assert list(df.columns) == expected_cols, f"Wrong columns: {list(df.columns)}"
    assert len(df) == 10000, f"Expected 10000 rows, got {len(df)}"
    
    failures = int(df["failure"].sum())
    print(f"  Dataset file: {csv_file} ({size_kb:.0f} KB)")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {len(df.columns)} (correct)")
    print(f"  Failures: {failures} ({failures/len(df)*100:.2f}%)")
    results.append(("Phase 2: Failure Logging", "PASS"))
except Exception as e:
    print(f"  ERROR: {e}")
    results.append(("Phase 2: Failure Logging", f"FAIL - {e}"))

print()

# ===== PHASE 3: Failure Prediction =====
print("PHASE 3: FAILURE PREDICTION")
predictor_file = os.path.join(base, "failure_predictor.joblib")
try:
    import joblib
    import numpy as np
    assert os.path.exists(predictor_file), f"Predictor not found: {predictor_file}"
    size_kb = os.path.getsize(predictor_file) / 1024
    
    model_fail = joblib.load(predictor_file)
    
    # Test prediction on sample
    sample = np.array([[0.01, 0.02, 0.03, 0.04, 1]])  # fake state+action
    pred = model_fail.predict(sample)
    prob = model_fail.predict_proba(sample)
    
    print(f"  Model file: {predictor_file} ({size_kb:.0f} KB)")
    print(f"  Model loads: OK")
    print(f"  Sample prediction: {pred[0]}")
    print(f"  Sample P(failure): {prob[0][1]:.4f}")
    results.append(("Phase 3: Failure Prediction", "PASS"))
except Exception as e:
    print(f"  ERROR: {e}")
    results.append(("Phase 3: Failure Prediction", f"FAIL - {e}"))

print()

# ===== PHASE 4: Policy Repair =====
print("PHASE 4: POLICY REPAIR")
repaired_file = os.path.join(base, "ppo_cartpole_repaired.zip")
try:
    assert os.path.exists(repaired_file), f"Repaired model not found: {repaired_file}"
    size_kb = os.path.getsize(repaired_file) / 1024
    
    repaired_model = PPO.load(os.path.join(base, "ppo_cartpole_repaired"))
    
    # Quick eval
    env = gym.make("CartPole-v1")
    obs, _ = env.reset()
    total_r = 0
    for _ in range(500):
        action, _ = repaired_model.predict(obs, deterministic=True)
        obs, r, done, trunc, _ = env.step(action)
        total_r += r
        if done or trunc:
            break
    env.close()
    
    print(f"  Model file: {repaired_file} ({size_kb:.0f} KB)")
    print(f"  Model loads: OK")
    print(f"  Quick eval reward: {total_r}")
    results.append(("Phase 4: Policy Repair", "PASS"))
except Exception as e:
    print(f"  ERROR: {e}")
    results.append(("Phase 4: Policy Repair", f"FAIL - {e}"))

print()

# ===== SUMMARY =====
print("=" * 55)
print("SUMMARY")
print("=" * 55)
all_pass = True
for name, status in results:
    icon = "[PASS]" if status == "PASS" else "[FAIL]"
    print(f"  {icon} {name}")
    if status != "PASS":
        all_pass = False

print()
if all_pass:
    print("  ALL 5 PHASES PASSED!")
else:
    print("  SOME PHASES FAILED -- see details above")
print("=" * 55)
