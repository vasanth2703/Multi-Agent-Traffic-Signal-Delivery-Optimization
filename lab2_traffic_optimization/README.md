# Lab Exercise 2: Multi-Agent Traffic Signal & Delivery Optimization

## Problem Statement
Design an agentic traffic management system for a small urban road network with traffic signals and delivery vehicles. Each intersection acts as an RL agent that controls signal timing, while a central fleet dispatcher coordinates delivery routes.

## Objectives
- Reduce congestion and average travel time
- Minimize delivery delays
- Optimize on-time delivery percentage

## Learning Objectives
- Model a multi-agent RL system with intersections as independent agents
- Define joint rewards for both traffic efficiency and on-time delivery
- Apply algorithms like MAPPO or QMIX for traffic signal control
- Explore hierarchical RL: fleet dispatcher (high-level) + signals (low-level)

## Project Structure
```
lab2_traffic_optimization/
├── README.md
├── requirements.txt
├── config/
│   ├── environment_config.py
│   └── training_config.py
├── environment/
│   ├── __init__.py
│   ├── traffic_environment.py
│   ├── intersection_agent.py
│   ├── fleet_dispatcher.py
│   └── delivery_vehicle.py
├── algorithms/
│   ├── __init__.py
│   ├── mappo.py
│   ├── qmix.py
│   └── hierarchical_rl.py
├── utils/
│   ├── __init__.py
│   ├── visualization.py
│   ├── metrics.py
│   └── or_tools_solver.py
├── training/
│   ├── __init__.py
│   ├── train_mappo.py
│   ├── train_qmix.py
│   └── train_hierarchical.py
├── evaluation/
│   ├── __init__.py
│   ├── evaluate_performance.py
│   └── compare_algorithms.py
├── experiments/
│   ├── run_experiments.py
│   └── results/
└── main.py
```

## Key Components

### 1. Traffic Environment
- Grid-world traffic simulation
- Multiple intersections with traffic signals
- Vehicle flow simulation
- Delivery vehicle routing

### 2. Multi-Agent System
- **Intersection Agents**: Control signal timing to minimize wait times
- **Fleet Dispatcher**: Coordinates delivery routes and schedules
- **Hierarchical Structure**: High-level dispatcher + low-level signals

### 3. Algorithms
- **MAPPO**: Multi-Agent Proximal Policy Optimization
- **QMIX**: Q-value mixing for cooperative multi-agent learning
- **Hierarchical RL**: Two-level optimization approach

### 4. Reward Function
Joint reward considering:
- Vehicle wait times at intersections
- Overall traffic throughput
- On-time delivery percentage
- Fuel consumption/CO2 emissions

## Expected Outcomes
Demonstrate how multi-agent DRL can outperform static timing in signal control and improve last-mile delivery efficiency.

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Configure environment: Edit `config/environment_config.py`
3. Run training: `python main.py --algorithm mappo --episodes 500 --eval_freq 5`
4. Evaluate results: `python evaluation/evaluate_performance.py`