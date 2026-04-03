"""
PHASE 4: POLICY REPAIR -- Retrain RL with failure-aware rewards
Uses the failure prediction model to modify rewards during training,
then compares normal vs repaired agent performance.
"""

import gymnasium as gym
from gymnasium import Wrapper
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np
import joblib

print("=" * 60)
print("PHASE 4: POLICY REPAIR (FAILURE-AWARE TRAINING)")
print("=" * 60)


# ══════════════════════════════════════════════════════════════
# Custom Gym wrapper that modifies rewards using failure model
# ══════════════════════════════════════════════════════════════
class FailureAwareRewardWrapper(Wrapper):
    """
    Wraps a Gym environment to adjust rewards based on predicted
    failure probability from a pre-trained failure classifier.
    
    adjusted_reward = reward * (1 - penalty_weight * P(failure | state, action))
    """

    def __init__(self, env, failure_model, penalty_weight=0.5):
        super().__init__(env)
        self.failure_model = failure_model
        self.penalty_weight = penalty_weight

    def step(self, action):
        obs = self._last_obs
        next_obs, reward, done, truncated, info = self.env.step(action)

        # Predict failure probability using safe feature construction
        features = np.concatenate([obs, [action]]).reshape(1, -1)
        failure_prob = self.failure_model.predict_proba(features)[0][1]

        # Modify reward (multiplicative scaling -- more stable than subtractive)
        adjusted_reward = reward * (1 - self.penalty_weight * failure_prob)

        # Store info for logging
        info["failure_prob"] = failure_prob
        info["original_reward"] = reward
        info["adjusted_reward"] = adjusted_reward

        self._last_obs = next_obs.copy()
        return next_obs, adjusted_reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs.copy()  # Safe copy to prevent reference bugs
        return obs, info


# ══════════════════════════════════════════════════════════════
# Evaluation helper
# ══════════════════════════════════════════════════════════════
def evaluate_agent(model, env_id, n_episodes=50, label="Agent"):
    """Evaluate an agent and return detailed statistics."""
    env = gym.make(env_id)
    episode_rewards = []
    episode_lengths = []
    failures = 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1

            if done or truncated:
                if done and steps < 200:  # CartPole max is 500; early done = failure
                    failures += 1
                episode_rewards.append(total_reward)
                episode_lengths.append(steps)
                break

    env.close()
    return {
        "label": label,
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "failures": failures,
        "failure_rate": failures / n_episodes * 100,
    }


# ══════════════════════════════════════════════════════════════
# Main execution
# ══════════════════════════════════════════════════════════════

# ── Step 1: Load failure prediction model ───────────────────
failure_model = joblib.load("failure_predictor.joblib")
print(f"\n[1] Loaded failure predictor from: failure_predictor.joblib")

# ── Step 2: Evaluate baseline (normal PPO) ──────────────────
print("\n[2] Evaluating BASELINE PPO agent...")
baseline_model = PPO.load("ppo_cartpole")
baseline_stats = evaluate_agent(baseline_model, "CartPole-v1", n_episodes=50, label="Normal RL")
print(f"    Mean reward  : {baseline_stats['mean_reward']:.2f} +/- {baseline_stats['std_reward']:.2f}")
print(f"    Mean length  : {baseline_stats['mean_length']:.1f}")
print(f"    Failures     : {baseline_stats['failures']}/50 ({baseline_stats['failure_rate']:.1f}%)")

# ── Step 3: Train failure-aware PPO ─────────────────────────
print("\n[3] Training FAILURE-AWARE PPO agent (10,000 timesteps)...")

base_env = gym.make("CartPole-v1")
wrapped_env = FailureAwareRewardWrapper(base_env, failure_model, penalty_weight=0.5)

repaired_model = PPO("MlpPolicy", wrapped_env, verbose=1, seed=42)
repaired_model.learn(total_timesteps=10_000)

repaired_model.save("ppo_cartpole_repaired")
wrapped_env.close()
print(f"    [OK] Repaired model saved")

# ── Step 4: Evaluate repaired agent ─────────────────────────
print("\n[4] Evaluating REPAIRED PPO agent...")
repaired_stats = evaluate_agent(repaired_model, "CartPole-v1", n_episodes=50, label="Repaired RL")
print(f"    Mean reward  : {repaired_stats['mean_reward']:.2f} +/- {repaired_stats['std_reward']:.2f}")
print(f"    Mean length  : {repaired_stats['mean_length']:.1f}")
print(f"    Failures     : {repaired_stats['failures']}/50 ({repaired_stats['failure_rate']:.1f}%)")

# ── Step 5: Comparison table ────────────────────────────────
print("\n" + "=" * 60)
print("COMPARISON: Normal RL vs Repaired RL")
print("=" * 60)
print(f"{'Metric':<20} {'Normal RL':>15} {'Repaired RL':>15}")
print("-" * 50)
print(f"{'Mean Reward':<20} {baseline_stats['mean_reward']:>15.2f} {repaired_stats['mean_reward']:>15.2f}")
print(f"{'Std Reward':<20} {baseline_stats['std_reward']:>15.2f} {repaired_stats['std_reward']:>15.2f}")
print(f"{'Mean Ep Length':<20} {baseline_stats['mean_length']:>15.1f} {repaired_stats['mean_length']:>15.1f}")
print(f"{'Failures (/50)':<20} {baseline_stats['failures']:>15d} {repaired_stats['failures']:>15d}")
print(f"{'Failure Rate %':<20} {baseline_stats['failure_rate']:>14.1f}% {repaired_stats['failure_rate']:>14.1f}%")

# Verdict
print("\n" + "-" * 50)
if repaired_stats['failure_rate'] < baseline_stats['failure_rate']:
    improvement = baseline_stats['failure_rate'] - repaired_stats['failure_rate']
    print(f">>> Repaired model has {improvement:.1f}% FEWER failures!")
elif repaired_stats['mean_reward'] > baseline_stats['mean_reward']:
    improvement = repaired_stats['mean_reward'] - baseline_stats['mean_reward']
    print(f">>> Repaired model achieved {improvement:.1f} HIGHER mean reward!")
else:
    print("--- Models perform similarly -- try more training steps or tuning penalty_weight")

print("\n" + "=" * 60)
print("[OK] PHASE 4 COMPLETE -- Policy repair experiment finished!")
print("=" * 60)
