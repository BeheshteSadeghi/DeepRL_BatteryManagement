# DeepRL Battery Management System (BESS) Optimization 🔋⚡

This repository contains a high-performance Deep Reinforcement Learning framework for optimizing Battery Energy Storage Systems (BESS) in Electric Vehicle (EV) charging infrastructures. By leveraging the Soft Actor-Critic (SAC) algorithm, this agent achieves significant operational efficiency and grid stability.

## 🚀 Key Results

Compared to traditional Rule-Based Control (RBC) systems, this DRL agent achieved:

- +371.7% Improvement in net operational reward.

- 123% Price Spread Arbitrage (Avg. Charge: $0.039 | Avg. Discharge: $0.088).

- 12x Reduction in performance risk through advanced Reward Shaping.

- Strict Constraint Adherence: SoC maintained within 10%–77% and Grid Load kept under 1.03 MW.

## 🧠 Methodology

The project focuses on Learning-Based Control rather than simple forecasting. Key technical features include:

- Algorithm: Soft Actor-Critic (SAC) for continuous action space optimization.

- Reward Shaping: A multi-objective function balancing profit, battery degradation, and customer satisfaction.

- Fresh Training: The model was trained from scratch to ensure an unbiased, robust policy.

- Environment: A custom-built OpenAI Gym environment simulating real-world energy price volatility and EV demand.

## 📊 Operational Insight

Detailed logs of the agent's performance (SoC levels, price arbitrage windows, and power flow) can be found in the /logs directory or visualized in the Final_Operation_Report.csv.

## 📖 Further Reading

I have documented the journey and technical nuances of this project in two Medium articles:

The Theoretical Foundation : https://medium.com/@itsmesut/from-forecasting-to-control-how-deep-reinforcement-learning-is-powering-the-next-generation-of-e9cb158e652e

Case Study: Achieving 371% Efficiency : https://medium.com/@itsmesut/from-forecasting-to-learning-based-control-how-deep-reinforcement-learning-is-transforming-battery-7fac1ea26417?postPublishedType=repub
