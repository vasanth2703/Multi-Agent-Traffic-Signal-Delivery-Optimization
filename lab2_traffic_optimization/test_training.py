"""
Test training functionality for Lab 2 Traffic Optimization
"""

import sys
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.environment_config import *
from config.training_config import *
from environment.traffic_environment import TrafficEnvironment
from algorithms.mappo import MAPPO
from utils.metrics import MetricsTracker


def test_short_training(episodes=20, render=False):
    """Test short training run to verify learning"""
    print(f"Testing short training run ({episodes} episodes)...")
    
    # Setup
    env = TrafficEnvironment()
    
    obs_dims = {
        'intersections': INTERSECTION_OBS_DIM,
        'dispatcher': DISPATCHER_OBS_DIM
    }
    
    action_dims = {
        'intersections': INTERSECTION_ACTION_SPACE,
        'dispatcher': DISPATCHER_ACTION_SPACE
    }
    
    agent = MAPPO(obs_dims, action_dims, MAPPO_CONFIG)
    metrics_tracker = MetricsTracker()
    
    episode_rewards = []
    episode_delays = []
    
    print("Starting training...")
    
    for episode in range(episodes):
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        # Run episode
        while episode_length < 100:  # Limit episode length for testing
            actions, log_probs = agent.get_actions(obs)
            next_obs, rewards, done, truncated, _ = env.step(actions)
            
            # Store experience
            agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
            
            episode_reward += rewards['global']
            episode_length += 1
            obs = next_obs
            
            if done or truncated:
                break
        
        # Update agent every few episodes
        if episode > 0 and episode % 5 == 0:
            agent.update()
        
        # Track metrics
        env_metrics = env.get_metrics()
        metrics_tracker.update(episode_reward, env_metrics)
        
        episode_rewards.append(episode_reward)
        episode_delays.append(env_metrics.get('total_delay', 0))
        
        if episode % 5 == 0:
            print(f"Episode {episode}: Reward={episode_reward:.2f}, "
                  f"Delay={env_metrics.get('total_delay', 0):.1f}, "
                  f"Throughput={env_metrics.get('throughput', 0)}")
    
    # Analysis
    print(f"\nTraining completed!")
    print(f"Final episode reward: {episode_rewards[-1]:.2f}")
    print(f"Average reward (last 5): {np.mean(episode_rewards[-5:]):.2f}")
    print(f"Average delay (last 5): {np.mean(episode_delays[-5:]):.1f}")
    
    # Check for improvement
    early_avg = np.mean(episode_rewards[:5]) if len(episode_rewards) >= 5 else episode_rewards[0]
    late_avg = np.mean(episode_rewards[-5:]) if len(episode_rewards) >= 5 else episode_rewards[-1]
    
    improvement = late_avg - early_avg
    print(f"Reward improvement: {improvement:.2f}")
    
    if improvement > 0:
        print("✓ Agent is learning (reward improved)")
    else:
        print("⚠ No clear improvement detected (may need more episodes)")
    
    return episode_rewards, episode_delays, metrics_tracker


def plot_training_results(episode_rewards, episode_delays):
    """Plot training results"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot rewards
    ax1.plot(episode_rewards)
    ax1.set_title('Episode Rewards')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.grid(True, alpha=0.3)
    
    # Plot delays
    ax2.plot(episode_delays)
    ax2.set_title('Total Delay per Episode')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Total Delay')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lab2_traffic_optimization/test_training_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Training plots saved to 'test_training_results.png'")


def test_algorithm_comparison():
    """Test different algorithms on same environment"""
    print("\nTesting algorithm comparison...")
    
    # This would test QMIX and Hierarchical RL as well
    # For now, just demonstrate the concept
    
    algorithms = ['MAPPO']  # Could add 'QMIX', 'Hierarchical'
    results = {}
    
    for alg_name in algorithms:
        print(f"Testing {alg_name}...")
        
        if alg_name == 'MAPPO':
            rewards, delays, _ = test_short_training(episodes=10, render=False)
            results[alg_name] = {
                'avg_reward': np.mean(rewards[-5:]),
                'avg_delay': np.mean(delays[-5:])
            }
    
    print("\nAlgorithm Comparison:")
    for alg, metrics in results.items():
        print(f"{alg}: Avg Reward={metrics['avg_reward']:.2f}, "
              f"Avg Delay={metrics['avg_delay']:.1f}")
    
    return results


def test_environment_variations():
    """Test different environment configurations"""
    print("\nTesting environment variations...")
    
    # Test with different vehicle spawn rates
    original_spawn_rate = VEHICLE_SPAWN_RATE
    
    spawn_rates = [0.1, 0.3, 0.5]
    results = {}
    
    for rate in spawn_rates:
        print(f"Testing with spawn rate {rate}...")
        
        # Temporarily modify spawn rate
        import lab2_traffic_optimization.config.environment_config as env_config
        env_config.VEHICLE_SPAWN_RATE = rate
        
        # Quick test
        env = TrafficEnvironment()
        obs, _ = env.reset()
        
        total_vehicles = 0
        for _ in range(50):  # 50 steps
            actions = {
                'intersections': [0, 0, 0, 0],
                'dispatcher': 0
            }
            obs, rewards, done, truncated, _ = env.step(actions)
            total_vehicles += len(env.vehicles)
            
            if done or truncated:
                break
        
        results[rate] = total_vehicles / 50
        print(f"Average vehicles per step: {results[rate]:.1f}")
    
    # Restore original spawn rate
    import lab2_traffic_optimization.config.environment_config as env_config
    env_config.VEHICLE_SPAWN_RATE = original_spawn_rate
    
    return results


def main():
    """Run training tests"""
    print("="*60)
    print("LAB 2 TRAFFIC OPTIMIZATION - TRAINING TESTS")
    print("="*60)
    
    try:
        # Test short training
        episode_rewards, episode_delays, metrics_tracker = test_short_training(episodes=20)
        
        # Plot results
        plot_training_results(episode_rewards, episode_delays)
        
        # Test algorithm comparison
        comparison_results = test_algorithm_comparison()
        
        # Test environment variations
        env_results = test_environment_variations()
        
        print("\n" + "="*60)
        print("🎉 TRAINING TESTS COMPLETED! 🎉")
        print("="*60)
        
        print("\nSummary:")
        print(f"- Completed {len(episode_rewards)} training episodes")
        print(f"- Final reward: {episode_rewards[-1]:.2f}")
        print(f"- Algorithm comparison: {len(comparison_results)} algorithms tested")
        print(f"- Environment variations: {len(env_results)} configurations tested")
        
        print("\nNext steps:")
        print("1. Run longer training: python main.py --episodes 500")
        print("2. Try different algorithms: python main.py --algorithm qmix")
        print("3. Run full experiments: python experiments/run_experiments.py")
        
        return True
        
    except Exception as e:
        print(f"✗ Training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    main()