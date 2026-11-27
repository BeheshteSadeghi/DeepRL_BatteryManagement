# Reinforcement Learning for Battery Dispatch

A Gymnasium simulation comparing Soft Actor-Critic (SAC) and a rule-based controller for battery storage and EV charging. Each 24-hour episode runs in 15-minute intervals.

```sh
python -m pip install -r requirements.txt
python benchmark_rbc.py --episodes 5
python train_agents.py --steps 10000 --device cpu --eval-episodes 5
```

Increase the training budget for a substantive comparison. Training saves a matching model and observation-normalization file under `models/sac_bess_ev/`. Run `python generate_real_comparison_plot.py` to compare the saved model with the rule-based policy on identical seeded episodes, or `python analyze_results.py` to inspect one dispatch run.

## Simulation and evaluation

The policies see battery state of charge, the time of day, power prices, and a short forecast window. Battery charging and discharging are limited by the state-of-charge bounds. The operating cost accounts for grid energy, battery degradation, and penalties. Reported evaluation cost comes from the environment's cost ledger.

The bundled [synthetic time series](mock_timeseries_data.csv) has market prices, underlying demand, and solar generation. To exercise the baseline with charging demand, supply a CSV with an additional `EV_Required_Power` column in kW and optionally `Connected_EVs`. The bundled series does not support conclusions about EV charging performance. The [original comparison chart](real_drl_vs_rbc_comparison.png) documents an earlier run and is separate from the corrected benchmark.

[Project case study](https://medium.com/@itsmesut/from-forecasting-to-learning-based-control-how-deep-reinforcement-learning-is-transforming-battery-7fac1ea26417)
