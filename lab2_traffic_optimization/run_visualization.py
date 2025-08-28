#!/usr/bin/env python
"""
Run Traffic Optimization Visualization

This script runs the visualization for the traffic optimization environment,
allowing users to visualize both training and evaluation of the MAPPO algorithm.
"""

import os
import sys
import argparse
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from environment.realistic_traffic_environment import RealisticTrafficEnvironment
from algorithms.mappo import MAPPO
from visualization.traffic_visualization import (
    TrafficVisualization, 
    visualize_training, 
    visualize_evaluation
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Run traffic optimization visualization")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval", "demo"],
                        help="Visualization mode: train, eval, or demo")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to visualize")
    parser.add_argument("--model_path", type=str, default="models/best_model.pth",
                        help="Path to model file for evaluation mode")
    parser.add_argument("--render_delay", type=float, default=0.1,
                        help="Delay between frames in seconds")
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_args()
    
    try:
        # Create environment
        print("Creating environment...")
        env = RealisticTrafficEnvironment()
        
        if args.mode == "train":
            # Create agent
            print("Creating MAPPO agent...")
            agent = MAPPO(env)
            
            # Visualize training
            print(f"Visualizing training for {args.episodes} episodes...")
            visualize_training(env, agent, args.episodes)
        
        elif args.mode == "eval":
            # Create agent and load model
            print("Creating MAPPO agent...")
            agent = MAPPO(env)
            
            # Load model if it exists
            if os.path.exists(args.model_path):
                print(f"Loading model from {args.model_path}...")
                agent.load(args.model_path)
            else:
                print(f"Warning: Model file {args.model_path} not found. Using untrained agent.")
            
            # Visualize evaluation
            print(f"Visualizing evaluation for {args.episodes} episodes...")
            visualize_evaluation(env, agent, args.episodes)
        
        else:  # demo mode
            # Create visualization
            print("Creating visualization...")
            vis = TrafficVisualization(env)
            
            # Run demo
            print("Running demo visualization...")
            import time
            import pygame
            
            running = True
            while running:
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                
                # Render
                vis.render()
                
                # Add delay
                time.sleep(args.render_delay)
            
            # Clean up
            vis.close()
    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()