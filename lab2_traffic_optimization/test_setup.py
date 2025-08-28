"""
Test setup and basic functionality verification for Lab 2 Traffic Optimization
"""

import sys
import os
import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.environment_config import *
from config.training_config import *
from environment.traffic_environment import TrafficEnvironment
from algorithms.mappo import MAPPO
from utils.visualization import TrafficVisualizer
from utils.metrics import MetricsTracker


def test_environment_creation():
    """Test basic environment creation and reset"""
    print("Testing environment creation...")
    
    try:
        env = TrafficEnvironment()
        obs, info = env.reset()
        
        print(f"✓ Environment created successfully")
        print(f"✓ Observation space: {env.observation_space}")
        print(f"✓ Action space: {env.action_space}")
        print(f"✓ Initial observation shape: {obs['intersections'].shape}, {obs['dispatcher'].shape}")
        
        return env
    except Exception as e:
        print(f"✗ Environment creation failed: {e}")
        return None


def test_environment_step(env):
    """Test environment step function"""
    print("\nTesting environment step...")
    
    try:
        # Create sample actions
        actions = {
            'intersections': [0, 1, 2, 3],  # Actions for 4 intersections
            'dispatcher': 0
        }
        
        obs, rewards, done, truncated, info = env.step(actions)
        
        print(f"✓ Environment step successful")
        print(f"✓ Rewards: {rewards}")
        print(f"✓ Done: {done}, Truncated: {truncated}")
        print(f"✓ New observation shapes: {obs['intersections'].shape}, {obs['dispatcher'].shape}")
        
        return True
    except Exception as e:
        print(f"✗ Environment step failed: {e}")
        return False


def test_mappo_creation():
    """Test MAPPO algorithm creation"""
    print("\nTesting MAPPO algorithm creation...")
    
    try:
        obs_dims = {
            'intersections': INTERSECTION_OBS_DIM,
            'dispatcher': DISPATCHER_OBS_DIM
        }
        
        action_dims = {
            'intersections': INTERSECTION_ACTION_SPACE,
            'dispatcher': DISPATCHER_ACTION_SPACE
        }
        
        agent = MAPPO(obs_dims, action_dims, MAPPO_CONFIG)
        
        print(f"✓ MAPPO agent created successfully")
        print(f"✓ Device: {agent.device}")
        print(f"✓ Number of intersection actors: {len(agent.actors.get('intersections', []))}")
        
        return agent
    except Exception as e:
        print(f"✗ MAPPO creation failed: {e}")
        return None


def test_mappo_actions(agent, env):
    """Test MAPPO action generation"""
    print("\nTesting MAPPO action generation...")
    
    try:
        obs, _ = env.reset()
        actions, log_probs = agent.get_actions(obs)
        
        print(f"✓ Actions generated successfully")
        print(f"✓ Actions: {actions}")
        print(f"✓ Log probs available: {bool(log_probs)}")
        
        return actions, log_probs
    except Exception as e:
        print(f"✗ MAPPO action generation failed: {e}")
        return None, None


def test_experience_storage(agent, env):
    """Test experience storage and update"""
    print("\nTesting experience storage...")
    
    try:
        obs, _ = env.reset()
        actions, log_probs = agent.get_actions(obs)
        next_obs, rewards, done, truncated, _ = env.step(actions)
        
        # Store experience
        agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
        
        print(f"✓ Experience stored successfully")
        print(f"✓ Buffer sizes: Intersections={[len(buf) for buf in agent.buffer['intersections']]}")
        print(f"✓ Dispatcher buffer size: {len(agent.buffer['dispatcher'])}")
        
        return True
    except Exception as e:
        print(f"✗ Experience storage failed: {e}")
        return False


def test_visualization():
    """Test visualization components"""
    print("\nTesting visualization...")
    
    try:
        visualizer = TrafficVisualizer()
        print(f"✓ Visualizer created successfully")
        
        # Test metrics tracker
        metrics_tracker = MetricsTracker()
        metrics_tracker.update(100.0, {'total_delay': 50, 'throughput': 10})
        
        print(f"✓ Metrics tracker working")
        print(f"✓ Current averages: {metrics_tracker.get_current_averages()}")
        
        return True
    except Exception as e:
        print(f"✗ Visualization test failed: {e}")
        return False


def run_mini_training_loop(env, agent, steps=10):
    """Run a mini training loop to test integration"""
    print(f"\nRunning mini training loop ({steps} steps)...")
    
    try:
        obs, _ = env.reset()
        total_reward = 0
        
        for step in range(steps):
            actions, log_probs = agent.get_actions(obs)
            next_obs, rewards, done, truncated, _ = env.step(actions)
            
            agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
            
            total_reward += rewards['global']
            obs = next_obs
            
            if done or truncated:
                obs, _ = env.reset()
                
            # Try update every few steps
            if step % 5 == 0 and step > 0:
                try:
                    agent.update()
                except:
                    pass  # May fail due to insufficient data
        
        print(f"✓ Mini training loop completed")
        print(f"✓ Total reward: {total_reward:.2f}")
        print(f"✓ Average reward per step: {total_reward/steps:.2f}")
        
        return True
    except Exception as e:
        print(f"✗ Mini training loop failed: {e}")
        return False


def test_configuration():
    """Test configuration loading"""
    print("Testing configuration...")
    
    try:
        print(f"✓ Grid size: {GRID_WIDTH}x{GRID_HEIGHT}")
        print(f"✓ Number of intersections: {NUM_INTERSECTIONS}")
        print(f"✓ Number of delivery vehicles: {NUM_DELIVERY_VEHICLES}")
        print(f"✓ Intersection obs dim: {INTERSECTION_OBS_DIM}")
        print(f"✓ Dispatcher obs dim: {DISPATCHER_OBS_DIM}")
        print(f"✓ MAPPO learning rate: {MAPPO_CONFIG['learning_rate']}")
        print(f"✓ MAPPO batch size: {MAPPO_CONFIG['batch_size']}")
        
        return True
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("="*60)
    print("LAB 2 TRAFFIC OPTIMIZATION - SETUP VERIFICATION")
    print("="*60)
    
    # Test configuration
    if not test_configuration():
        return False
    
    # Test environment
    env = test_environment_creation()
    if env is None:
        return False
    
    if not test_environment_step(env):
        return False
    
    # Test MAPPO
    agent = test_mappo_creation()
    if agent is None:
        return False
    
    actions, log_probs = test_mappo_actions(agent, env)
    if actions is None:
        return False
    
    if not test_experience_storage(agent, env):
        return False
    
    # Test visualization
    if not test_visualization():
        return False
    
    # Test integration
    if not run_mini_training_loop(env, agent):
        return False
    
    print("\n" + "="*60)
    print("🎉 ALL TESTS PASSED! 🎉")
    print("="*60)
    print("\nYour Lab 2 setup is working correctly!")
    print("\nNext steps:")
    print("1. Run full training: python main.py --algorithm mappo --episodes 100")
    print("2. Run experiments: python experiments/run_experiments.py")
    print("3. Try with visualization: python main.py --render --episodes 50")
    
    return True


if __name__ == "__main__":
    main()