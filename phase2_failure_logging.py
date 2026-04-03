"""
PHASE 2: FAILURE LOGGING — Detect RL failures and collect dataset
Runs the trained agent, logs state-action-reward tuples, and flags failures.
"""

import gymnasium as gym
from stable_baselines3 import PPO
import pandas as pd
import numpy as np

print("=" * 60)
print("PHASE 2: FAILURE LOGGING")
print("=" * 60)

# ── Step 1: Load trained model ──────────────────────────────
model_path = "ppo_cartpole"
model = PPO.load(model_path)
env = gym.make("CartPole-v1")
print(f"\n[1] Loaded model from: {model_path}")


# ── Step 2: Define failure condition ────────────────────────
def is_failure(done, truncated, step_count):
    """
    A failure occurs when the episode terminates prematurely.
    CartPole max = 500 steps; anything under 100 is clearly bad.
    Any 'done' (pole fell or cart out of bounds) counts as failure.
    """
    if done:  # Any termination = failure (pole fell / cart OOB)
        return True
    if step_count < 100:  # Episode too short = agent struggling
        return True
    return False


# ── Step 3: Collect dataset ─────────────────────────────────
print("\n[2] Collecting dataset (10,000 steps)...")

dataset = []
obs, _ = env.reset()
episode_step = 0
episode_count = 0
failure_count = 0

for i in range(10_000):
    action, _ = model.predict(obs, deterministic=True)
    next_obs, reward, done, truncated, _ = env.step(action)
    episode_step += 1

    failure = is_failure(done, truncated, episode_step)
    if failure:
        failure_count += 1

    # Store as flat row: [obs[0..3], action, reward, next_obs[0..3], failure]
    row = list(obs) + [int(action), reward] + list(next_obs) + [int(failure)]
    dataset.append(row)

    obs = next_obs

    if done or truncated:
        episode_count += 1
        episode_step = 0
        obs, _ = env.reset()

env.close()

# ── Step 4: Save dataset ────────────────────────────────────
columns = [
    "cart_pos", "cart_vel", "pole_angle", "pole_ang_vel",
    "action", "reward",
    "next_cart_pos", "next_cart_vel", "next_pole_angle", "next_pole_ang_vel",
    "failure"
]

df = pd.DataFrame(dataset, columns=columns)

csv_path = "rl_dataset.csv"
df.to_csv(csv_path, index=False)

print(f"\n[3] Dataset saved to: {csv_path}")
print(f"    Total steps      : {len(df)}")
print(f"    Episodes         : {episode_count}")
print(f"    Failure steps    : {failure_count}")
print(f"    Failure rate     : {failure_count / len(df) * 100:.2f}%")
print(f"\n    First 5 rows:")
print(df.head().to_string(index=False))

print("\n" + "=" * 60)
print("[OK] PHASE 2 COMPLETE -- Failure dataset collected!")
print("=" * 60)
