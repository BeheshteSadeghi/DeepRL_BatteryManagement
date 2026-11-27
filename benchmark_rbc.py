import argparse
from pathlib import Path

import numpy as np

from BESS_EV_Env import BESS_EV_Env, BESS_SOC_MAX, BESS_SOC_MIN, N_FORECAST_STEPS


def rule_based_controller(obs, action_space, ev_required_mw=None):
    state_of_charge, price = obs[0], obs[3]
    prices = obs[5:5 + N_FORECAST_STEPS]
    low, high = np.percentile(np.r_[price, prices], [25, 75])
    battery = 0.0
    if price >= high and state_of_charge > BESS_SOC_MIN:
        battery = action_space.low[0]
    elif price <= low and state_of_charge < BESS_SOC_MAX:
        battery = action_space.high[0]
    if ev_required_mw is None:
        ev_required_mw = obs[5 + N_FORECAST_STEPS]
    ev = np.clip(ev_required_mw, action_space.low[1], action_space.high[1])
    return np.array([battery, ev], dtype=np.float32)


def run_rule_based_episode(env, seed):
    obs, info = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        action = rule_based_controller(obs, env.action_space, info["ev_required_mw"])
        obs, _, terminated, truncated, info = env.step(action)
    return info["accumulated_cost"]


def execute_rbc_benchmark(data_path=None, num_episodes=5):
    if num_episodes < 1:
        raise ValueError('Run at least one episode.')
    env = BESS_EV_Env(data_path)
    try:
        costs = [run_rule_based_episode(env, seed) for seed in range(num_episodes)]
    finally:
        env.close()
    for index, cost in enumerate(costs, start=1):
        print(f'Episode {index}: cost {cost:.2f}')
    print(f'Mean operating cost: {np.mean(costs):.2f} ± {np.std(costs):.2f}')
    return np.mean(costs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the rule-based controller.')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--episodes', type=int, default=5)
    args = parser.parse_args()
    execute_rbc_benchmark(args.data, args.episodes)
