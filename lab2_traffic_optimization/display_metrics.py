#!/usr/bin/env python
"""
Display Traffic Optimization Metrics

This script runs the main.py with MAPPO algorithm and displays the key metrics
focusing on travel time, throughput, and on-time delivery percentage.
"""

import os
import sys
import argparse
import subprocess
import re


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Display Traffic Optimization Metrics')
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of episodes to train')
    parser.add_argument('--eval_episodes', type=int, default=5,
                        help='Number of episodes for final evaluation')
    return parser.parse_args()


def run_main_script(episodes, eval_freq):
    """Run the main.py script and capture output"""
    cmd = f"py -3.12 main.py --algorithm mappo --episodes {episodes} --eval_freq {eval_freq}"
    print(f"Running: {cmd}\n")
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error running main.py: {e}")
        print(f"Output: {e.stdout}")
        print(f"Error: {e.stderr}")
        return None


def extract_metrics(output):
    """Extract metrics from the output"""
    if not output:
        return {}
    
    # Extract final evaluation metrics
    metrics = {}
    
    # Look for the final evaluation section
    eval_section = re.search(r"Final Performance:\s*([\s\S]*?)(?:\n\n|$)", output)
    if eval_section:
        eval_text = eval_section.group(1)
        
        # Extract reward
        reward_match = re.search(r"Average Reward:\s*([\-0-9.]+)\s*±\s*([0-9.]+)", eval_text)
        if reward_match:
            metrics['avg_reward'] = float(reward_match.group(1))
            metrics['std_reward'] = float(reward_match.group(2))
        
        # Extract delay (travel time)
        delay_match = re.search(r"Average Delay:\s*([0-9.]+)", eval_text)
        if delay_match:
            metrics['avg_delay'] = float(delay_match.group(1))
        
        # Extract late deliveries
        late_match = re.search(r"Late Deliveries:\s*([0-9.]+)", eval_text)
        if late_match:
            metrics['late_deliveries'] = float(late_match.group(1))
        
        # Extract throughput
        throughput_match = re.search(r"Throughput:\s*([0-9.]+)", eval_text)
        if throughput_match:
            metrics['throughput'] = float(throughput_match.group(1))
        
        # Extract on-time delivery rate
        ontime_match = re.search(r"On-time Delivery Rate:\s*([0-9.]+)", eval_text)
        if ontime_match:
            metrics['on_time_rate'] = float(ontime_match.group(1))
        
        # Extract fuel consumption
        fuel_match = re.search(r"Fuel Consumption:\s*([0-9.]+)", eval_text)
        if fuel_match:
            metrics['fuel_consumption'] = float(fuel_match.group(1))
    
    return metrics


def display_metrics(metrics):
    """Display metrics in a formatted table"""
    if not metrics:
        print("No metrics available.")
        return
    
    # Display header
    print("\n" + "=" * 50)
    print("TRAFFIC OPTIMIZATION METRICS")
    print("=" * 50)
    
    # Display metrics in a simple format
    print(f"{'Metric':<30} {'Value':<20}")
    print("-" * 50)
    print(f"{'Average Reward':<30} {metrics.get('avg_reward', 0):.2f} ± {metrics.get('std_reward', 0):.2f}")
    print(f"{'Average Delay (Travel Time)':<30} {metrics.get('avg_delay', 0):.2f}")
    print(f"{'Throughput':<30} {metrics.get('throughput', 0):.2f}")
    print(f"{'On-time Delivery Rate':<30} {metrics.get('on_time_rate', 0):.2f}")
    print(f"{'Late Deliveries':<30} {metrics.get('late_deliveries', 0):.2f}")
    print(f"{'Fuel Consumption':<30} {metrics.get('fuel_consumption', 0):.2f}")
    print("\n")


def main():
    """Main function"""
    args = parse_args()
    
    print("=" * 60)
    print("TRAFFIC OPTIMIZATION METRICS DISPLAY")
    print("=" * 60)
    
    # Run main.py and capture output
    output = run_main_script(args.episodes, args.episodes // 2)
    
    # Extract metrics
    metrics = extract_metrics(output)
    
    # Display metrics
    display_metrics(metrics)
    
    # Provide interpretation
    print("Interpretation:")
    print("1. Travel Time: Lower average delay indicates better traffic flow")
    print("2. Throughput: Higher throughput indicates more vehicles served")
    print("3. On-time Delivery: Higher rate indicates better delivery performance")
    print("\nThese metrics demonstrate how multi-agent DRL can optimize")
    print("traffic signal control and improve last-mile delivery efficiency.")


if __name__ == "__main__":
    main()