import argparse
import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize 
from stable_baselines3.common.callbacks import EvalCallback
from BESS_EV_Env import BESS_EV_Env 
from benchmark_rbc import run_rule_based_episode

# ==============================================================================
# 1. SETUP CONSTANTS
# ==============================================================================

# Training configuration 
# MODIFICATION 1: Increased Total Timesteps for better stability and network training
TOTAL_TIMESTEPS = 2_000_000 # Increased to 2 million steps for large network
N_ENVS = 4
EVAL_FREQ = 25_000
N_TEST_EPISODES = 20 # Number of episodes for final evaluation (SAC vs RBC)

# Directories
LOG_DIR = "./logs/sac_bess_ev/"
MODEL_DIR = "./models/sac_bess_ev/"

# Create directories if they don't exist
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ==============================================================================
# 2. HELPER FUNCTIONS: ENV CREATION AND EVALUATION
# ==============================================================================

def create_and_wrap_env(n_envs: int, seed: int = 0):
    """Creates vectorized and normalized environments."""
    env_id = lambda: BESS_EV_Env() 
    vec_env = make_vec_env(env_id, n_envs=n_envs, seed=seed)

    # Observation Normalization using VecNormalize (REQUIRED for SAC stability)
    vec_env = VecNormalize(
        vec_env, 
        norm_obs=True, 
        norm_reward=False, 
        gamma=0.99
    )
    return vec_env

def evaluate_agent_performance(trained_model, env_stats_wrapper, num_episodes):
    """Compare policies on independent copies of the same seeded episodes."""
    env = BESS_EV_Env()
    sac_costs, rbc_costs = [], []
    try:
        for seed in range(num_episodes):
            obs, info = env.reset(seed=seed)
            terminated = truncated = False
            while not (terminated or truncated):
                obs_normalized = env_stats_wrapper.normalize_obs(obs)
                action, _ = trained_model.predict(obs_normalized, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
            sac_costs.append(info["accumulated_cost"])
            rbc_costs.append(run_rule_based_episode(env, seed))
    finally:
        env.close()
    return np.mean(sac_costs), np.std(sac_costs), np.mean(rbc_costs), np.std(rbc_costs)


def train_sac_agent(total_timesteps=TOTAL_TIMESTEPS, device="auto"):
    print("--- Week 3, Wednesday: Training with SAC Hyperparameters ---")
    
    # 1. Instantiate Training Environment
    training_env = create_and_wrap_env(n_envs=N_ENVS, seed=0) 
    
    # 2. Setup Callbacks
    eval_env_for_callback = create_and_wrap_env(n_envs=1, seed=42)
    eval_callback = EvalCallback(
        eval_env_for_callback, 
        best_model_save_path=MODEL_DIR, 
        log_path=LOG_DIR, 
        eval_freq=EVAL_FREQ, 
        deterministic=True, 
        render=False,
        n_eval_episodes=5 
    )

    # 3. Define the SAC Model
    model = SAC(
        policy="MlpPolicy",
        env=training_env,
        learning_rate=1e-4, 
        buffer_size=100_000, 
        gamma=0.99, 
        verbose=1, 
        seed=0,
        policy_kwargs=dict(net_arch=dict(pi=[400, 300], qf=[400, 300])), # Larger network
        # CRITICAL MODIFICATION: Increase batch size for stable gradient estimation
        batch_size=512, # Increased from default 256 to 512
        target_entropy='auto', # Automatic entropy adjustment
        device=device
    )

    print(f"SAC Model initialized. Starting training for {total_timesteps} timesteps...")

    # 4. Train the Agent
    model.learn(
        total_timesteps=total_timesteps,
        log_interval=4,
        callback=eval_callback 
    )

    # 5. Save the Final Model and Normalization Wrapper
    model_path = os.path.join(MODEL_DIR, "sac_final.zip")
    model.save(model_path)
    # Save VecNormalize statistics for later loading/testing
    training_env.save(os.path.join(MODEL_DIR, "vec_normalize.pkl"))
    
    print(f"\nTraining complete. Final model saved to: {model_path}")
    
    # Return model and the normalized environment wrapper
    return model, training_env 

# ==============================================================================
# 4. EXECUTION AND FINAL REPORTING (POST CONTENT GENERATION)
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAC and benchmark against rule-based dispatch.")
    parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-episodes", type=int, default=N_TEST_EPISODES)
    args = parser.parse_args()
    if min(args.steps, args.eval_episodes) < 1:
        parser.error("Steps and evaluation episodes must be positive.")
    model, training_env = train_sac_agent(args.steps, args.device)
    try:
        sac, sac_std, baseline, baseline_std = evaluate_agent_performance(model, training_env, args.eval_episodes)
        print(f"SAC operating cost: {sac:.2f} ± {sac_std:.2f}")
        print(f"Rule-based operating cost: {baseline:.2f} ± {baseline_std:.2f}")
    finally:
        training_env.close()
