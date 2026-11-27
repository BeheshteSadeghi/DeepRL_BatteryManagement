from pathlib import Path

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

# ==============================================================================
# 1. SYSTEM CONSTANTS
# ==============================================================================
TIME_STEP_MINUTES = 15
DT_HOURS = TIME_STEP_MINUTES / 60 

# --- BESS Parameters ---
BESS_P_MAX_MW = 1.0 
BESS_E_NOM_MWH = 4.0
BESS_EFFICIENCY_CH = 0.95 
BESS_EFFICIENCY_DIS = 0.95 
BESS_SOC_MIN = 0.10 
BESS_SOC_MAX = 0.90 

# --- EV Fleet Parameters ---
EV_PORTS = 10 
MAX_POWER_PER_PORT_KW = 50
EV_MAX_ALLOCATION_MW = (EV_PORTS * MAX_POWER_PER_PORT_KW) / 1000.0 

# --- Environment/DRL Parameters ---
N_FORECAST_STEPS = 8 
GRID_P_MAX_MW = 5.0

# --- Reward and Penalty Coefficients ---
# We use coefficients instead of hard constants to make penalties proportional
GRID_LIMIT_PENALTY_COEFF = 100.0  # Penalty per MW exceeded
SOC_VIOLATION_PENALTY_COEFF = 200.0 # Penalty per % exceeded
COST_PER_UNSATISFIED_KWH = 5.0

# --- Battery Degradation Model ---
BATTERY_LIFECYCLE_80DOD = 4000 
BATTERY_REPLACEMENT_COST = 500000.0
FCE_COST = BATTERY_REPLACEMENT_COST / BATTERY_LIFECYCLE_80DOD 
DOD_COEFF_A = 1.0 
DOD_EXPONENT_B = 1.5 

# ==============================================================================
# 2. CUSTOM ENVIRONMENT CLASS
# ==============================================================================

class BESS_EV_Env(gym.Env):
    def __init__(self, data_path=None):
        super().__init__()
        
        self.BESS_E_NOM_MWH = BESS_E_NOM_MWH
        self.FCE_COST = FCE_COST
        self.DOD_COEFF_A = DOD_COEFF_A
        self.DOD_EXPONENT_B = DOD_EXPONENT_B
        self.DT_HOURS = DT_HOURS

        data_path = data_path or Path(__file__).with_name('mock_timeseries_data.csv')
        try:
            self.full_data = pd.read_csv(data_path, index_col=0, parse_dates=True)
        except FileNotFoundError:
            print(f"Error: Data file not found at {data_path}.")
            raise
            
        self.full_data = self.full_data.sort_index()
        if not {'Price', 'Load_Demand'} <= set(self.full_data):
            raise ValueError('The input needs Price and Load_Demand columns.')
        self.episode_data = None 
        self.current_step = 0
        self.max_steps_per_episode = 96 

        # Action Space: [BESS_Power, EV_Allocation]
        action_low = np.array([-BESS_P_MAX_MW, 0.0], dtype=np.float32)
        action_high = np.array([BESS_P_MAX_MW, EV_MAX_ALLOCATION_MW], dtype=np.float32)
        self.action_space = spaces.Box(low=action_low, high=action_high, dtype=np.float32)

        # Observation Space 
        low_bounds_current = np.array([BESS_SOC_MIN, -1.0, -1.0, 0.0, 0.0]) 
        high_bounds_current = np.array([BESS_SOC_MAX, 1.0, 1.0, 0.50, 1.0]) 

        low_bounds_forecast = np.array([0.0] * N_FORECAST_STEPS * 2)
        high_bounds_forecast = np.array([0.50] * N_FORECAST_STEPS + [EV_MAX_ALLOCATION_MW * 2] * N_FORECAST_STEPS) 
        
        observation_low = np.concatenate([low_bounds_current, low_bounds_forecast]).astype(np.float32)
        observation_high = np.concatenate([high_bounds_current, high_bounds_forecast]).astype(np.float32)
        
        self.observation_space = spaces.Box(low=observation_low, high=observation_high, dtype=np.float32)

        self.current_soc = None
        self.accumulated_cost = 0.0
        
    def _get_info(self):
        required = 0.0
        if self.current_step < self.max_steps_per_episode:
            required = self._calculate_ev_required(self.episode_data.iloc[self.current_step])
        return {"accumulated_cost": self.accumulated_cost, "ev_required_mw": required, **self.last_dispatch}

    def _calculate_ev_required(self, current_data):
        if 'EV_Required_Power' in current_data:
            return current_data['EV_Required_Power'] / 1000.0 
        return 0.0

    def _get_observation(self):
        observation_step = min(self.current_step, self.max_steps_per_episode - 1)
        current_data = self.episode_data.iloc[observation_step]
        hour = current_data.name.hour + current_data.name.minute / 60
        time_sin = np.sin(2 * np.pi * hour / 24)
        time_cos = np.cos(2 * np.pi * hour / 24)
        
        current_ev_count = current_data['Connected_EVs'] if 'Connected_EVs' in current_data else 0
        
        current_state = np.array([
            self.current_soc,
            time_sin,
            time_cos,
            current_data['Price'],
            current_ev_count / float(EV_PORTS)
        ])
        
        # Forecast
        forecast_start = observation_step + 1
        forecast_end = forecast_start + N_FORECAST_STEPS
        forecast_slice = self.episode_data.iloc[forecast_start : forecast_end]
        
        price_forecast = forecast_slice['Price'].values
        if 'EV_Required_Power' in forecast_slice:
            ev_demand_forecast = forecast_slice['EV_Required_Power'].values / 1000.0 
        else:
            ev_demand_forecast = np.zeros(len(price_forecast))
        
        padding_needed = N_FORECAST_STEPS - len(price_forecast)
        if padding_needed > 0:
            last_price = price_forecast[-1] if price_forecast.size > 0 else 0.0
            price_forecast = np.pad(price_forecast, (0, padding_needed), 'constant', constant_values=last_price)
            last_ev_demand = ev_demand_forecast[-1] if ev_demand_forecast.size > 0 else 0.0
            ev_demand_forecast = np.pad(ev_demand_forecast, (0, padding_needed), 'constant', constant_values=last_ev_demand)

        forecast_state = np.concatenate([price_forecast, ev_demand_forecast])
        return np.concatenate([current_state, forecast_state]).astype(np.float32)

    def _update_bess_soc(self, power_mw):
        if power_mw > 0:  # Charging 
            energy_change_mwh = power_mw * DT_HOURS * BESS_EFFICIENCY_CH
        elif power_mw < 0: # Discharging 
            energy_change_mwh = (power_mw * DT_HOURS) / BESS_EFFICIENCY_DIS
        else:
            energy_change_mwh = 0
            
        soc_change = energy_change_mwh / BESS_E_NOM_MWH
        next_soc_unclipped = self.current_soc + soc_change
        self.current_soc = np.clip(next_soc_unclipped, BESS_SOC_MIN, BESS_SOC_MAX)
        return next_soc_unclipped

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        data_length = len(self.full_data)
        if data_length < self.max_steps_per_episode:
            raise ValueError('A simulation episode needs at least 96 quarter-hour observations.')
        start_index = self.np_random.integers(0, data_length - self.max_steps_per_episode + 1)
        self.episode_data = self.full_data.iloc[start_index : start_index + self.max_steps_per_episode].copy()
        self.current_step = 0
        self.current_soc = self.np_random.uniform(BESS_SOC_MIN, BESS_SOC_MAX)
        self.accumulated_cost = 0.0
        self.last_dispatch = {}
        return self._get_observation(), self._get_info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        prev_soc_step = self.current_soc

        # 1. Action & Data
        requested_bess, requested_ev = np.clip(action, self.action_space.low, self.action_space.high)
        max_discharge = (self.current_soc - BESS_SOC_MIN) * BESS_E_NOM_MWH * BESS_EFFICIENCY_DIS / DT_HOURS
        max_charge = (BESS_SOC_MAX - self.current_soc) * BESS_E_NOM_MWH / (BESS_EFFICIENCY_CH * DT_HOURS)
        P_BESS = np.clip(requested_bess, -max_discharge, max_charge)
        current_data = self.episode_data.iloc[self.current_step]
        P_Load = current_data['Load_Demand'] / 1000.0 
        Price = current_data['Price'] 
        P_PV = current_data['PV_Gen'] / 1000.0 if 'PV_Gen' in current_data else 0.0

        # 2. Dynamics
        self._update_bess_soc(P_BESS)
        P_EV_Required = self._calculate_ev_required(current_data)
        P_EV_Allocation = min(requested_ev, P_EV_Required)
        P_Grid_Net = P_Load + P_EV_Allocation + P_BESS - P_PV
        self.last_dispatch = {"battery_mw": float(P_BESS), "ev_allocated_mw": float(P_EV_Allocation)}
        
        # 3. Reward Components
        
        # A. Cost Grid (Financial)
        Cost_Grid = (P_Grid_Net * DT_HOURS) * Price * 1000.0 

        # B. NON-LINEAR Cost Degradation
        Energy_BESS_Throughput_MWh = abs(P_BESS) * DT_HOURS 
        soc_diff = abs(self.current_soc - prev_soc_step)
        dod_penalty_factor = self.DOD_COEFF_A * (soc_diff ** self.DOD_EXPONENT_B) 
        Cost_Degradation = self.FCE_COST * (Energy_BESS_Throughput_MWh / self.BESS_E_NOM_MWH) * dod_penalty_factor 
        
        # C. Proportional Constraint Penalties (REPLACED HARD_PENALTY)
        # Grid Limit Penalty: Proportional to the violation amount
        excess_grid_power = max(0, abs(P_Grid_Net) - GRID_P_MAX_MW)
        Cost_Penalty_GridLimit = excess_grid_power * GRID_LIMIT_PENALTY_COEFF
        
        # SoC Limit Penalty: Proportional to how much it tried to over/under charge
        inaccessible_energy = abs(requested_bess - P_BESS) * DT_HOURS
        Cost_Penalty_SoC = inaccessible_energy / BESS_E_NOM_MWH * SOC_VIOLATION_PENALTY_COEFF
        
        # D. EV Satisfaction
        Unsatisfied_MW = max(0.0, P_EV_Required - P_EV_Allocation)
        Cost_Penalty_EV = (Unsatisfied_MW * DT_HOURS) * COST_PER_UNSATISFIED_KWH * 1000.0
        
        # E. Strategic Buffer Reward: Extra motivation to keep battery ready
        strategic_reserve_reward = 0.05 * self.current_soc 

        # 4. Final Reward
        Total_Cost = Cost_Grid + Cost_Degradation + Cost_Penalty_SoC + Cost_Penalty_GridLimit + Cost_Penalty_EV
        reward = -Total_Cost + strategic_reserve_reward

        self.accumulated_cost += Total_Cost
        self.current_step += 1
        
        terminated = self.current_step >= self.max_steps_per_episode
        next_observation = self._get_observation()
        
        return next_observation, reward, terminated, False, self._get_info()
