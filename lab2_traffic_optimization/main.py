"""
Main entry point for traffic optimization experiments
"""

import argparse
import numpy as np
import torch
import wandb
from typing import Dict

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.environment_config import *
from config.training_config import *
from environment.realistic_traffic_environment import RealisticTrafficEnvironment as TrafficEnvironment
from algorithms.mappo import MAPPO
from utils.visualization import TrafficVisualizer
from utils.metrics import MetricsTracker


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Multi-Agent Traffic Optimization')
    
    parser.add_argument('--algorithm', type=str, default='mappo',
                       choices=['mappo', 'qmix', 'hierarchical'],
                       help='RL algorithm to use')
    
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    
    parser.add_argument('--eval_freq', type=int, default=100,
                       help='Evaluation frequency')
    
    parser.add_argument('--render', action='store_true',
                       help='Render environment during training')
    
    parser.add_argument('--save_dir', type=str, default='./models',
                       help='Directory to save models')
    
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Directory for logs')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases for logging')
    
    return parser.parse_args()


def setup_experiment(args):
    """Setup experiment environment and logging"""
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Initialize environment
    env = TrafficEnvironment()
    
    # Setup observation and action dimensions
    obs_dims = {
        'intersections': INTERSECTION_OBS_DIM,
        'dispatcher': DISPATCHER_OBS_DIM
    }
    
    # For algorithms, we need to know the number of agents and action space sizes
    action_space_dims = {
        'intersections': INTERSECTION_ACTION_SPACE,
        'dispatcher': DISPATCHER_ACTION_SPACE
    }
    
    # Initialize algorithm
    if args.algorithm == 'mappo':
        agent = MAPPO(obs_dims, action_space_dims, MAPPO_CONFIG)
    else:
        raise NotImplementedError(f"Algorithm {args.algorithm} not implemented yet")
    
    # Initialize utilities
    visualizer = TrafficVisualizer() if args.render else None
    metrics_tracker = MetricsTracker()
    
    # Setup logging
    if args.use_wandb:
        wandb.init(
            project="traffic-optimization",
            config={
                'algorithm': args.algorithm,
                'episodes': args.episodes,
                'seed': args.seed,
                **MAPPO_CONFIG
            }
        )
    
    return env, agent, visualizer, metrics_tracker


def train_episode(env, agent, visualizer=None):
    """Train for one episode"""
    
    obs, _ = env.reset()
    episode_reward = 0
    episode_length = 0
    
    while True:
        # Get actions
        actions, log_probs = agent.get_actions(obs)
        
        # Execute actions
        next_obs, rewards, done, truncated, info = env.step(actions)
        
        # Store experience
        agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
        
        # Update metrics
        episode_reward += rewards['global']
        episode_length += 1
        
        # Render if requested
        if visualizer:
            visualizer.render(env)
        
        obs = next_obs
        
        if done or truncated:
            break
    
    return episode_reward, episode_length, env.get_metrics()


def evaluate_agent(env, agent, n_episodes=10):
    """Evaluate agent performance"""
    
    total_rewards = []
    total_metrics = {
        'total_delay': [],
        'late_deliveries': [],
        'throughput': [],
        'fuel_consumption': []
    }
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        
        while True:
            actions, _ = agent.get_actions(obs, deterministic=True)
            obs, rewards, done, truncated, _ = env.step(actions)
            episode_reward += rewards['global']
            
            if done or truncated:
                break
        
        total_rewards.append(episode_reward)
        metrics = env.get_metrics()
        
        for key in total_metrics:
            if key in metrics:
                total_metrics[key].append(metrics[key])
    
    # Calculate averages
    avg_metrics = {
        'avg_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards)
    }
    
    for key, values in total_metrics.items():
        if values:
            avg_metrics[f'avg_{key}'] = np.mean(values)
            avg_metrics[f'std_{key}'] = np.std(values)
    
    return avg_metrics


def main():
    """Main training loop"""
    
    args = parse_args()
    
    # Setup experiment
    env, agent, visualizer, metrics_tracker = setup_experiment(args)
    
    # Create directories for saving models and logs
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    print(f"Starting training with {args.algorithm.upper()}")
    print(f"Episodes: {args.episodes}")
    print(f"Environment: {GRID_WIDTH}x{GRID_HEIGHT} grid with {NUM_INTERSECTIONS} intersections")
    print(f"Delivery vehicles: {NUM_DELIVERY_VEHICLES}")
    print("-" * 60)
    
    best_reward = float('-inf')
    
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
        
        # Print progress for every episode (brief)
        if episode % 1 == 0:  # Every episode
            print(f"Episode {episode}: Reward={episode_reward:.2f}, Steps={episode_length}, Delay={env_metrics.get('total_delay', 0):.1f}")
        
        # Detailed evaluation
        if episode % args.eval_freq == 0:
            eval_metrics = evaluate_agent(env, agent)
            
            print(f"Episode {episode}")
            print(f"  Training Reward: {episode_reward:.2f}")
            print(f"  Eval Reward: {eval_metrics['avg_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
            print(f"  Avg Delay: {eval_metrics.get('avg_total_delay', 0):.2f}")
            print(f"  Late Deliveries: {eval_metrics.get('avg_late_deliveries', 0):.2f}")
            print(f"  Throughput: {eval_metrics.get('avg_throughput', 0):.2f}")
            
            # Save best model
            if eval_metrics['avg_reward'] > best_reward:
                best_reward = eval_metrics['avg_reward']
                agent.save_models(f"{args.save_dir}/best_model.pth")
                print(f"  New best model saved! Reward: {best_reward:.2f}")
            
            # Log to wandb
            if args.use_wandb:
                wandb.log({
                    'episode': episode,
                    'train_reward': episode_reward,
                    'eval_reward': eval_metrics['avg_reward'],
                    'eval_reward_std': eval_metrics['std_reward'],
                    **{k: v for k, v in eval_metrics.items() if k.startswith('avg_')}
                })
            
            print("-" * 60)
    
    # Final evaluation
    print("Training completed!")
    final_metrics = evaluate_agent(env, agent, n_episodes=50)
    
    print("Final Performance:")
    print(f"  Average Reward: {final_metrics['avg_reward']:.2f} ± {final_metrics['std_reward']:.2f}")
    print(f"  Average Delay: {final_metrics.get('avg_total_delay', 0):.2f}")
    print(f"  Late Deliveries: {final_metrics.get('avg_late_deliveries', 0):.2f}")
    print(f"  Throughput: {final_metrics.get('avg_throughput', 0):.2f}")
    
    # Save final model
    agent.save_models(f"{args.save_dir}/final_model.pth")
    
    if args.use_wandb:
        wandb.log(final_metrics)
        wandb.finish()


if __name__ == "__main__":
    main()