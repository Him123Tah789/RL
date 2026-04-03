"""
PHASE 0: SETUP - Test GPU and Gym
Verifies that PyTorch (with GPU) and Gymnasium are working correctly.
"""

import torch
import gymnasium as gym

print("=" * 60)
print("PHASE 0: ENVIRONMENT SETUP TEST")
print("=" * 60)

# --- Test 1: GPU Detection ---
print("\n[1] PyTorch GPU Test")
print(f"    PyTorch version : {torch.__version__}")
print(f"    CUDA available  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    CUDA device     : {torch.cuda.get_device_name(0)}")
    print(f"    CUDA version    : {torch.version.cuda}")
else:
    print("    [!] No GPU detected -- training will use CPU (still works)")

# --- Test 2: Gymnasium ---
print("\n[2] Gymnasium Test")
env = gym.make("CartPole-v1")
obs, info = env.reset()
print(f"    Gym version     : {gym.__version__}")
print(f"    Environment     : CartPole-v1")
print(f"    Observation     : {obs}")
print(f"    Obs shape       : {obs.shape}")
print(f"    Action space    : {env.action_space}")
env.close()

print("\n" + "=" * 60)
print("[OK] PHASE 0 COMPLETE -- Everything is working!")
print("=" * 60)
