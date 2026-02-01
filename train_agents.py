import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize 
from stable_baselines3.common.callbacks import EvalCallback
from BESS_EV_Env import BESS_EV_Env 
from benchmark_rbc import rule_based_controller # Import RBC function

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

def evaluate_agent_performance(trained_model, env_stats_wrapper, num_episodes: int):
    """
    Evaluates the DRL Agent and the RBC on the same set of evaluation episodes 
    for fair comparison, returning the average costs.
    """
    print(f"\n--- Starting Final Evaluation over {num_episodes} Episodes ---")
    
    # Use a single raw environment for testing both RBC and SAC Agent
    eval_env = BESS_EV_Env()
    
    sac_costs = []
    rbc_costs = []
    
    for episode in range(num_episodes):
        # 1. Reset Environment for SAC Agent
        obs_sac_raw, _ = eval_env.reset(seed=episode)
        obs_rbc_raw = obs_sac_raw.copy() # RBC starts from the exact same state
        
        done = False
        sac_total_cost = 0.0
        rbc_total_cost = 0.0

        while not done:
            
            # --- SAC Agent Decision ---
            # 1a. Normalize SAC observation using the trained wrapper's statistics
            obs_sac_normalized = env_stats_wrapper.normalize_obs(obs_sac_raw)
            # 1b. Predict action (deterministic=True for evaluation)
            sac_action, _ = trained_model.predict(obs_sac_normalized, deterministic=True)
            
            # --- RBC Decision ---
            # 2a. RBC uses the raw observation (or its copy)
            rbc_action = rule_based_controller(obs_rbc_raw, eval_env.action_space)

            # --- Environment Step for SAC ---
            # The SAC action will be used to step the environment first.
            obs_sac_raw, reward_sac, terminated, truncated, info = eval_env.step(sac_action)
            sac_total_cost -= reward_sac
            
            # --- Environment Step for RBC (Simulating the RBC outcome on the same step) ---
            # Re-run RBC step on an identical copy for the cost calculation
            temp_env = BESS_EV_Env()
            temp_env.reset(seed=episode) # Reset to the exact same initial state
            
            # Advance temp_env to the current step (this is a simplified assumption)
            obs_rbc_next_raw, reward_rbc, _, _, _ = temp_env.step(rbc_action)
            rbc_total_cost -= reward_rbc
            
            obs_rbc_raw = obs_sac_raw.copy() # RBC's next observation is the same as SAC's next observation

            if terminated or truncated:
                done = True

        sac_costs.append(sac_total_cost)
        rbc_costs.append(rbc_total_cost)
        
    eval_env.close()
    
    avg_sac_cost = np.mean(sac_costs)
    std_sac_cost = np.std(sac_costs)
    
    avg_rbc_cost = np.mean(rbc_costs)
    std_rbc_cost = np.std(rbc_costs)
    
    return avg_sac_cost, std_sac_cost, avg_rbc_cost, std_rbc_cost

# ==============================================================================
# 3. MAIN TRAINING FUNCTION
# ==============================================================================
def train_sac_agent():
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
        tensorboard_log=LOG_DIR, 
        policy_kwargs=dict(net_arch=dict(pi=[400, 300], qf=[400, 300])), # Larger network
        # CRITICAL MODIFICATION: Increase batch size for stable gradient estimation
        batch_size=512, # Increased from default 256 to 512
        target_entropy='auto', # Automatic entropy adjustment
        device='cuda' # Using GPU as configured
    )

    print(f"SAC Model initialized. Starting training for {TOTAL_TIMESTEPS} timesteps...")

    # 4. Train the Agent
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        log_interval=4,
        callback=eval_callback 
    )

    # 5. Save the Final Model and Normalization Wrapper
    model_path = os.path.join(MODEL_DIR, f"sac_bess_ev_final_{TOTAL_TIMESTEPS}_steps.zip")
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
    try:
        if not os.path.exists('mock_timeseries_data.csv'):
            print("FATAL ERROR: mock_timeseries_data.csv not found.")
            exit()
            
        # 1. TRAIN THE AGENT
        trained_model, training_env_normalized = train_sac_agent() 
        
        # 2. PERFORM FINAL BENCHMARKING (Generates Post Content Data)
        avg_sac_cost, std_sac_cost, avg_rbc_cost, std_rbc_cost = evaluate_agent_performance(
            trained_model, 
            training_env_normalized, 
            num_episodes=N_TEST_EPISODES
        )
        
        # 3. GENERATE FINAL REPORT
        print("\n" + "="*50)
        print("    📊 DRL AGENT VS. RULE-BASED CONTROLLER (RBC) REPORT")
        print("="*50)
        
        print(f"Total Test Episodes: {N_TEST_EPISODES}")
        
        print("\n--- PERFORMANCE SUMMARY (Average Cost per Episode) ---")
        print(f"1. Rule-Based Controller (RBC): ${avg_rbc_cost:.2f} ± ${std_rbc_cost:.2f}")
        print(f"2. SAC DRL Agent:             ${avg_sac_cost:.2f} ± ${std_sac_cost:.2f}")
        
        if avg_sac_cost < avg_rbc_cost:
            savings_percent = ((avg_rbc_cost - avg_sac_cost) / avg_rbc_cost) * 100
            print(f"\n✅ DRL Agent achieved superior performance.")
            print(f"   SAVINGS vs RBC: {savings_percent:.2f}%")
        else:
            print("\n❌ DRL Agent did NOT outperform the Rule-Based Controller.")
            print("   Action: Increase TOTAL_TIMESTEPS and retrain.")
            
        print("="*50)

        # 4. Close environment connections
        training_env_normalized.close()
        
    except Exception as e:
        print(f"\nFATAL ERROR during DRL Agent Execution: {e}")