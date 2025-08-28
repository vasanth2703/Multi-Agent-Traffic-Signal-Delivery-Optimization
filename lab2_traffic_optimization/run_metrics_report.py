#!/usr/bin/env python
"""
Traffic Optimization Metrics Report Generator

This script runs a training session and generates a detailed metrics report
focusing on travel time, throughput, and on-time delivery percentage.
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import setup_experiment, train_episode, evaluate_agent
from utils.metrics import MetricsTracker, PerformanceAnalyzer


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Traffic Optimization Metrics Report')
    parser.add_argument('--algorithm', type=str, default='mappo', choices=['mappo', 'qmix', 'hierarchical'],
                        help='RL algorithm to use')
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of episodes to train')
    parser.add_argument('--eval_freq', type=int, default=2,
                        help='Evaluation frequency (episodes)')
    parser.add_argument('--eval_episodes', type=int, default=5,
                        help='Number of episodes for final evaluation')
    parser.add_argument('--render', action='store_true',
                        help='Render environment')
    parser.add_argument('--save_dir', type=str, default='./models',
                        help='Directory to save models')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory to save logs')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--use_wandb', action='store_true',
                        help='Use Weights & Biases for logging')
    parser.add_argument('--report_path', type=str, default='./metrics_report.md',
                        help='Path to save the metrics report')
    return parser.parse_args()


def generate_metrics_report(metrics_tracker, final_metrics, args):
    """Generate a detailed metrics report"""
    # Create report directory if it doesn't exist
    report_dir = os.path.dirname(args.report_path)
    if report_dir and not os.path.exists(report_dir):
        os.makedirs(report_dir)
    
    # Get metrics history
    metrics_history = metrics_tracker.get_episode_metrics()
    
    # Analyze metrics
    analyzer = PerformanceAnalyzer()
    traffic_analysis = analyzer.analyze_traffic_efficiency(metrics_history)
    delivery_analysis = analyzer.analyze_delivery_performance(metrics_history)
    
    # Generate report
    with open(args.report_path, 'w') as f:
        f.write(f"# Traffic Optimization Metrics Report\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"## Experiment Setup\n\n")
        f.write(f"- **Algorithm:** {args.algorithm.upper()}\n")
        f.write(f"- **Episodes:** {args.episodes}\n")
        f.write(f"- **Evaluation Episodes:** {args.eval_episodes}\n\n")
        
        f.write(f"## Performance Metrics\n\n")
        
        # Traffic Efficiency Metrics
        f.write(f"### Traffic Efficiency\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Average Delay | {final_metrics.get('avg_total_delay', 0):.2f} |\n")
        f.write(f"| Throughput | {final_metrics.get('avg_throughput', 0):.2f} |\n")
        f.write(f"| Efficiency Ratio | {traffic_analysis.get('avg_efficiency_ratio', 0):.4f} |\n")
        f.write(f"| Efficiency Improvement | {traffic_analysis.get('efficiency_improvement', 0):.2f}% |\n\n")
        
        # Delivery Performance Metrics
        f.write(f"### Delivery Performance\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| On-time Delivery Rate | {delivery_analysis.get('avg_on_time_rate', 0):.2f} |\n")
        f.write(f"| Late Deliveries | {final_metrics.get('avg_late_deliveries', 0):.2f} |\n")
        f.write(f"| On-time Rate Improvement | {delivery_analysis.get('on_time_rate_improvement', 0):.2f}% |\n\n")
        
        # Environmental Impact
        f.write(f"### Environmental Impact\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Fuel Consumption | {final_metrics.get('avg_fuel_consumption', 0):.2f} |\n\n")
        
        # Overall Performance
        f.write(f"## Overall Performance\n\n")
        f.write(f"- **Average Reward:** {final_metrics['avg_reward']:.2f} ± {final_metrics['std_reward']:.2f}\n")
        
        # Improvement Summary
        f.write(f"\n## Improvement Summary\n\n")
        f.write(f"- **Traffic Efficiency:** Reduced average delay by {traffic_analysis.get('efficiency_improvement', 0):.2f}%\n")
        f.write(f"- **Delivery Performance:** Improved on-time delivery rate by {delivery_analysis.get('on_time_rate_improvement', 0):.2f}%\n")
    
    print(f"\nMetrics report generated: {args.report_path}")


def main():
    """Main function"""
    args = parse_args()
    
    print("="*60)
    print("TRAFFIC OPTIMIZATION METRICS REPORT")
    print("="*60)
    
    # Setup experiment
    env, agent, visualizer, metrics_tracker = setup_experiment(args)
    
    print(f"Running {args.algorithm.upper()} for {args.episodes} episodes...")
    
    # Training loop
    for episode in range(args.episodes):
        # Training episode
        episode_reward, episode_length, env_metrics = train_episode(
            env, agent, visualizer
        )
        
        # Update agent
        if episode % 10 == 0:  # Update every 10 episodes
            agent.update()
        
        # Track metrics
        metrics_tracker.update(episode_reward, env_metrics)
        
        # Print progress
        print(f"Episode {episode}: Reward={episode_reward:.2f}, Steps={episode_length}, Delay={env_metrics.get('total_delay', 0):.1f}")
        
        # Evaluation
        if episode % args.eval_freq == 0:
            eval_metrics = evaluate_agent(env, agent)
            
            print(f"  Eval Reward: {eval_metrics['avg_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
            print(f"  Avg Delay: {eval_metrics.get('avg_total_delay', 0):.2f}")
            print(f"  Late Deliveries: {eval_metrics.get('avg_late_deliveries', 0):.2f}")
            print(f"  Throughput: {eval_metrics.get('avg_throughput', 0):.2f}")
            print(f"  On-time Rate: {1 - eval_metrics.get('avg_late_deliveries', 0) / 5:.2f}")
            print("-" * 60)
    
    # Final evaluation with more episodes
    print("\nRunning final evaluation...")
    final_metrics = evaluate_agent(env, agent, n_episodes=args.eval_episodes)
    
    print("\nFinal Performance:")
    print(f"  Average Reward: {final_metrics['avg_reward']:.2f} ± {final_metrics['std_reward']:.2f}")
    print(f"  Average Delay: {final_metrics.get('avg_total_delay', 0):.2f}")
    print(f"  Late Deliveries: {final_metrics.get('avg_late_deliveries', 0):.2f}")
    print(f"  Throughput: {final_metrics.get('avg_throughput', 0):.2f}")
    print(f"  On-time Delivery Rate: {1 - final_metrics.get('avg_late_deliveries', 0) / 5:.2f}")
    print(f"  Fuel Consumption: {final_metrics.get('avg_fuel_consumption', 0):.2f}")
    
    # Generate metrics report
    generate_metrics_report(metrics_tracker, final_metrics, args)


if __name__ == "__main__":
    main()