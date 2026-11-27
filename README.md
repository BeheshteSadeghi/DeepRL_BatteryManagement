# Battery Dispatch with Reinforcement Learning

Compares SAC and rule-based dispatch in a battery and EV-charging simulation.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | Gymnasium · Stable Baselines3 · Python |
| Entry point | [`BESS_EV_Env.py`](BESS_EV_Env.py) |
| Focus | reinforcement-learning · battery-storage · gymnasium · energy-system · stable-baselines3 |

## How it works

```mermaid
flowchart LR
    A["Market and load interval"]
    B["policy"]
    C["feasible dispatch"]
    D["cost ledger"]
    E["matched-seed comparison"]
    A --> B --> C --> D --> E
```

## Quick start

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

## Verification

The rule-based benchmark and a short CPU training smoke run completed on the bundled series. Both policies were evaluated with matching seeds.

## Repository map

| Path | Purpose |
| --- | --- |
| [`BESS_EV_Env.py`](BESS_EV_Env.py) | Simulation |
| [`benchmark_rbc.py`](benchmark_rbc.py) | Rule-based control |
| [`train_agents.py`](train_agents.py) | SAC training |
| [`generate_real_comparison_plot.py`](generate_real_comparison_plot.py) | Comparison report |

## Scope

The bundled series excludes measured EV demand. The reference plot is an earlier run and does not establish gains for the corrected comparison.
