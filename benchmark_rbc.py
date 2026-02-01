import os
import numpy as np
from BESS_EV_Env import BESS_EV_Env
from gymnasium import spaces 

# ==============================================================================
# 1. RULE-BASED CONTROLLER (RBC) IMPLEMENTATION
# ==============================================================================

# Constants from BESS_EV_Env.py for internal use
BESS_SOC_MIN = 0.10
BESS_SOC_MAX = 0.90
EV_MAX_ALLOCATION_MW = 0.5 # Assuming EV_MAX_ALLOCATION_MW is 0.5 based on constants file

def rule_based_controller(obs: np.ndarray, action_space: spaces.Box) -> np.ndarray:
    """
    Rule-Based Controller (RBC) for energy storage dispatch and EV charging.
    
    Logic: 
    1. EV Allocation: Prioritize fully meeting the required EV power.
    2. BESS Dispatch: Use the 25%/75% price quartile rule for arbitrage.
    
    Args:
        obs: The current observation array from the environment.
        action_space: The environment's action space (used for max/min values).
        
    Returns:
        A NumPy array representing the continuous action [P_BESS, P_EV_Allocation].
    """
    
    # CRITICAL: The observation indices must match BESS_EV_Env.py (5 current components + 4 price forecast + 4 EV demand forecast)
    # 0: SoC, 1/2: Time, 3: Current Price, 4: Current EV Congestion (Normalized)
    # 5-8: Price Forecast, 9-12: EV Demand Forecast (in MW)
    
    current_soc = obs[0]
    current_price = obs[3] # Current Price is at index 3
    
    # Use forecast prices from index 5 to 8 (4 steps)
    price_forecasts_extended = obs[5:9] 
    
    # Current EV Required Power (Index 9 is the first EV Demand Forecast - use the first step of forecast as current required power)
    # NOTE: Since the current EV congestion is at index 4 (normalized), 
    # and we need the *required power* in MW, we use the forecast component from index 9.
    current_ev_required_mw = obs[9] # Assuming obs[9] is P_EV_Required in MW from the data
    
    # Initialize the two-component action array
    action = np.zeros(2, dtype=np.float32)
    
    # --- 1. EV ALLOCATION RULE (Priority 1: Must satisfy EV demand) ---
    
    # Allocate maximum required power, up to the maximum physical allocation limit (0.5 MW)
    P_EV_Allocation = np.clip(current_ev_required_mw, 0.0, EV_MAX_ALLOCATION_MW)
    action[1] = P_EV_Allocation
    
    # --- 2. BESS DISPATCH RULE (Arbitrage) ---
    
    # Determine the quartiles of the forecasted prices (including the current price for robustness)
    all_prices = np.concatenate(([current_price], price_forecasts_extended))
    
    if len(all_prices) > 1:
        thresholds = np.percentile(all_prices, [25, 75])
        low_price_threshold = thresholds[0]
        high_price_threshold = thresholds[1]
    else:
        # Fallback if no forecast is available
        low_price_threshold = current_price * 0.9 
        high_price_threshold = current_price * 1.1

    P_BESS = 0.0
    
    # DISCHARGE RULE (Sell at peak price)
    if current_price >= high_price_threshold:
        # Discharge only if SoC is above the minimum limit
        if current_soc > BESS_SOC_MIN:
            # P_BESS is negative for discharge
            P_BESS = action_space.low[0] # Max Discharge (-BESS_P_MAX_MW, e.g., -1.0 MW)
            
    # CHARGE RULE (Buy at low price)
    elif current_price <= low_price_threshold:
        # Charge only if SoC is below the maximum limit
        if current_soc < BESS_SOC_MAX:
            # P_BESS is positive for charge
            P_BESS = action_space.high[0] # Max Charge (BESS_P_MAX_MW, e.g., 1.0 MW)
            
    action[0] = P_BESS
    
    # 3. Final clip (ensures P_BESS and P_EV_Allocation respect their defined bounds)
    # Note: Clipping P_BESS to its limits is usually done implicitly by setting it to action_space.low/high[0]
    action = np.clip(action, action_space.low, action_space.high)

    return action

# ==============================================================================
# 2. BENCHMARK EXECUTION
# ==============================================================================

def execute_rbc_benchmark(data_path='mock_timeseries_data.csv', num_episodes=5):
    """Executes the RBC over multiple episodes and reports the average cost."""
    
    if not os.path.exists(data_path):
        print(f"FATAL ERROR: {data_path} not found.")
        print("Please ensure the data_simulator.py was run successfully.")
        return 0.0

    print(f"--- Starting Rule-Based Controller Benchmarking over {num_episodes} episodes ---")
    
    rbc_env = BESS_EV_Env(data_path=data_path)
    all_episode_costs = []
    
    for episode in range(num_episodes):
        obs, info = rbc_env.reset()
        terminated = False
        truncated = False
        total_rbc_cost = 0.0
        step_count = 0

        while not terminated and not truncated:
            # 1. RBC determines the action
            action = rule_based_controller(obs, rbc_env.action_space)
            
            # 2. Environment executes the action
            obs, reward, terminated, truncated, info = rbc_env.step(action)
            
            # Since reward = -cost, cost = -reward
            total_rbc_cost -= reward
            step_count += 1
        
        all_episode_costs.append(total_rbc_cost)
        print(f"Episode {episode+1}: Cost = ${total_rbc_cost:.2f}")

    rbc_env.close()
    
    avg_rbc_cost = np.mean(all_episode_costs)
    std_rbc_cost = np.std(all_episode_costs)
    
    print(f"\nBenchmarking Complete: Ran {num_episodes} episodes.")
    print(f"Average Total Operational Cost (RBC): ${avg_rbc_cost:.2f} ± ${std_rbc_cost:.2f}")
    
    return avg_rbc_cost

if __name__ == "__main__":
    avg_cost = execute_rbc_benchmark(num_episodes=10)
    
    # The result of this average cost will be the benchmark against which 
    # your DRL agent's performance is measured.
    # DRL agents should ideally achieve a lower average cost than this RBC.