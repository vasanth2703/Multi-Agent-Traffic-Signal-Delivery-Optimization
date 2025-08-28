"""
Basic test for Lab 2 Traffic Optimization - avoiding import * issues
"""

import sys
import os
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import specific items to avoid import * issues
from config.environment_config import (
    GRID_WIDTH, GRID_HEIGHT, NUM_INTERSECTIONS,
    INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM,
    INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
)
from config.training_config import MAPPO_CONFIG
from environment.traffic_environment import TrafficEnvironment
from algorithms.mappo import MAPPO

def test_basic_functionality():
    """Test basic functionality"""
    print("Testing basic functionality...")
    
    try:
        # Create environment
        env = TrafficEnvironment()
        print("✓ Environment created")
        
        # Reset environment
        obs, info = env.reset()
        print("✓ Environment reset successful")
        print(f"  Observation shapes: intersections={obs['intersections'].shape}, dispatcher={obs['dispatcher'].shape}")
        
        # Create MAPPO agent
        obs_dims = {
            'intersections': INTERSECTION_OBS_DIM,
            'dispatcher': DISPATCHER_OBS_DIM
        }
        
        action_dims = {
            'intersections': INTERSECTION_ACTION_SPACE,
            'dispatcher': DISPATCHER_ACTION_SPACE
        }
        
        agent = MAPPO(obs_dims, action_dims)
        print("✓ MAPPO agent created")
        
        # Get actions
        actions, log_probs = agent.get_actions(obs)
        print("✓ Actions generated")
        print(f"  Actions: {actions}")
        
        # Take environment step
        next_obs, rewards, done, truncated, info = env.step(actions)
        print("✓ Environment step successful")
        print(f"  Rewards: {rewards}")
        
        # Store experience
        agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
        print("✓ Experience stored")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_mini_episodes():
    """Run a few mini episodes"""
    print("\nRunning mini episodes...")
    
    try:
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
        
        agent = MAPPO(obs_dims, action_dims)
        
        total_reward = 0
        
        for episode in range(3):
            print(f"  Episode {episode + 1}:")
            
            obs, _ = env.reset()
            episode_reward = 0
            
            for step in range(5):  # Very short episodes
                actions, log_probs = agent.get_actions(obs)
                next_obs, rewards, done, truncated, _ = env.step(actions)
                
                agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
                
                episode_reward += rewards['global']
                obs = next_obs
                
                if done or truncated:
                    break
            
            total_reward += episode_reward
            print(f"    Reward: {episode_reward:.2f}")
        
        print(f"✓ Mini episodes completed")
        print(f"  Total reward: {total_reward:.2f}")
        print(f"  Average reward: {total_reward/3:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Mini episodes failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("="*50)
    print("LAB 2 TRAFFIC OPTIMIZATION - BASIC TEST")
    print("="*50)
    
    print(f"Configuration:")
    print(f"  Grid size: {GRID_WIDTH}x{GRID_HEIGHT}")
    print(f"  Intersections: {NUM_INTERSECTIONS}")
    print(f"  Intersection obs dim: {INTERSECTION_OBS_DIM}")
    print(f"  Dispatcher obs dim: {DISPATCHER_OBS_DIM}")
    print(f"  Intersection action space: {INTERSECTION_ACTION_SPACE}")
    print(f"  Dispatcher action space: {DISPATCHER_ACTION_SPACE}")
    print()
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Basic functionality test failed!")
        return False
    
    # Run mini episodes
    if not run_mini_episodes():
        print("\n❌ Mini episodes test failed!")
        return False
    
    print("\n" + "="*50)
    print("🎉 ALL TESTS PASSED! 🎉")
    print("="*50)
    print("\nYour Lab 2 setup is working correctly!")
    print("\nNext steps:")
    print("1. Run full training: python main.py --algorithm mappo --episodes 100")
    print("2. Try with visualization: python main.py --algorithm mappo --episodes 50 --render")
    print("3. Run experiments: python experiments/run_experiments.py")
    
    return True

if __name__ == "__main__":
    main()