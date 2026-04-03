"""
PHASE 1: BASELINE RL — Train PPO on CartPole-v1
Trains a PPO agent using Stable-Baselines3 and evaluates it.
"""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np

print("=" * 60)
print("PHASE 1: BASELINE RL TRAINING")
print("=" * 60)

# ── Step 1: Create environment ──────────────────────────────
env = gym.make("CartPole-v1")
print(f"\n[1] Environment created: CartPole-v1")
print(f"    Observation space: {env.observation_space}")
print(f"    Action space     : {env.action_space}")

# ── Step 2: Train PPO model ─────────────────────────────────
print("\n[2] Training PPO agent (10,000 timesteps)...")
model = PPO("MlpPolicy", env, verbose=1, seed=42)
model.learn(total_timesteps=10_000)

# Save the model
model_path = "ppo_cartpole"
model.save(model_path)
print(f"\n    [OK] Model saved to: {model_path}")

# ── Step 3: Evaluate the trained agent ──────────────────────
print("\n[3] Evaluating trained agent...")
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=20)
print(f"    Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")

# ── Step 4: Run a demo episode ──────────────────────────────
print("\n[4] Running demo episode...")
obs, _ = env.reset()
total_reward = 0
steps = 0

for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, _ = env.step(action)
    total_reward += reward
    steps += 1

    if done or truncated:
        break

print(f"    Episode length : {steps}")
print(f"    Total reward   : {total_reward}")

env.close()

print("\n" + "=" * 60)
print("[OK] PHASE 1 COMPLETE -- PPO agent trained and evaluated!")
print("=" * 60)
