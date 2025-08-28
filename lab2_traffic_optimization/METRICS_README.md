# Traffic Optimization Metrics Guide

This guide explains how to run the metrics collection scripts and interpret the results for the traffic optimization project using multi-agent deep reinforcement learning (DRL).

## Key Metrics

The following key metrics are tracked to evaluate the performance of the traffic optimization system:

### Traffic Efficiency Metrics

- **Average Delay (Travel Time)**: Measures the average time vehicles spend waiting at intersections. Lower values indicate better traffic flow.
- **Throughput**: The number of vehicles that successfully pass through the traffic network in a given time period. Higher values indicate better traffic flow.
- **Efficiency Ratio**: A composite metric that combines delay and throughput to provide an overall measure of traffic efficiency.

### Delivery Performance Metrics

- **On-time Delivery Rate**: The percentage of deliveries that arrive on time. Higher values indicate better delivery performance.
- **Late Deliveries**: The number of deliveries that arrive late. Lower values indicate better delivery performance.

### Environmental Impact

- **Fuel Consumption**: An estimate of the fuel used by vehicles in the simulation. Lower values indicate better environmental performance.

## Running the Metrics Scripts

### 1. Metrics Report Generator

This script runs a training session and generates a detailed metrics report focusing on travel time, throughput, and on-time delivery percentage.

```bash
python run_metrics_report.py --algorithm mappo --episodes 10 --eval_freq 2 --eval_episodes 5
```

Options:
- `--algorithm`: RL algorithm to use (default: mappo)
- `--episodes`: Number of episodes to train (default: 10)
- `--eval_freq`: Evaluation frequency in episodes (default: 2)
- `--eval_episodes`: Number of episodes for final evaluation (default: 5)
- `--report_path`: Path to save the metrics report (default: ./metrics_report.md)

### 2. Comparison Script

This script runs a comparison between static timing (baseline) and MAPPO algorithm, focusing on metrics like travel time, throughput, and on-time delivery percentage.

```bash
python run_comparison.py --episodes 10 --eval_episodes 5
```

Options:
- `--episodes`: Number of episodes to train (default: 10)
- `--eval_episodes`: Number of episodes for evaluation (default: 5)
- `--report_path`: Path to save the comparison report (default: ./comparison_report.md)
- `--plot_path`: Directory to save comparison plots (default: ./comparison_plots)

### 3. Visualization Script

This script generates visualizations for key metrics from training results.

```bash
python visualize_metrics.py --log_file ./logs/metrics_log.json --output_dir ./visualizations
```

Options:
- `--log_file`: Path to the metrics log file (required)
- `--output_dir`: Directory to save visualizations (default: ./visualizations)
- `--compare`: Compare with baseline if available
- `--baseline_log`: Path to the baseline metrics log file

## Interpreting the Results

### Metrics Report

The metrics report provides a comprehensive overview of the performance of the traffic optimization system. It includes:

1. **Traffic Efficiency**: Average delay, throughput, and efficiency ratio.
2. **Delivery Performance**: On-time delivery rate and late deliveries.
3. **Environmental Impact**: Fuel consumption.

### Comparison Report

The comparison report shows how the MAPPO algorithm performs compared to the static timing baseline. It includes:

1. **Performance Comparison**: Side-by-side comparison of key metrics.
2. **Improvement Summary**: Percentage improvements in travel time, throughput, and on-time delivery.
3. **Comparison Plots**: Visual representation of the performance differences.

### Visualizations

The visualization script generates several plots to help interpret the results:

1. **Training Progress**: Shows how metrics evolve during training.
2. **Comparison Charts**: Bar charts comparing MAPPO and static timing.
3. **Radar Chart**: A normalized comparison of all metrics in a single view.

## Expected Outcomes

When properly configured, the multi-agent DRL approach (MAPPO) should demonstrate significant improvements over static timing in the following areas:

1. **Reduced Travel Time**: Lower average delay at intersections.
2. **Increased Throughput**: More vehicles successfully passing through the network.
3. **Improved On-time Delivery**: Higher percentage of deliveries arriving on time.

These improvements demonstrate how multi-agent DRL can outperform static timing in signal control and improve last-mile delivery efficiency.

## Example Interpretation

Here's an example of how to interpret the comparison results:

```
Performance Comparison:
  Metric          | Static Timing | MAPPO
  ----------------|--------------|-------
  Average Reward  | -150.00      | -95.25
  Average Delay   | 85.00        | 45.30
  Throughput      | 12.50        | 18.75
  Late Deliveries | 3.20         | 1.10
  On-time Rate    | 0.36         | 0.78
```

In this example:
- MAPPO reduces average delay by 46.7% compared to static timing
- MAPPO increases throughput by 50.0%
- MAPPO improves on-time delivery rate from 36% to 78%

These results clearly demonstrate the superiority of the multi-agent DRL approach over static timing for traffic optimization and last-mile delivery efficiency.