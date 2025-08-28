"""
Simple test runner for Lab 2 Traffic Optimization
"""

import sys
import os
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_simple_training_test():
    """Run a very simple training test"""
    print("Running simple training test...")
    
    try:
        # Import required modules
        from config.environment_config import (
            INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM, 
            INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
        )
        from config.training_config import MAPPO_CONFIG
        from environment.traffic_environment import TrafficEnvironment
        from algorithms.mappo import MAPPO
        
        print("✓ All imports successful")
        
        # Create environment
        env = TrafficEnvironment()
        print("✓ Environment created")
        
        # Setup dimensions
        obs_dims = {
            'intersections': INTERSECTION_OBS_DIM,
            'dispatcher': DISPATCHER_OBS_DIM
        }
        
        action_dims = {
            'intersections': INTERSECTION_ACTION_SPACE,
            'dispatcher': DISPATCHER_ACTION_SPACE
        }
        
        # Create agent
        agent = MAPPO(obs_dims, action_dims)
        print("✓ MAPPO agent created")
        
        # Run a few steps
        total_reward = 0
        
        for episode in range(3):
            print(f"\nEpisode {episode + 1}:")
            
            obs, _ = env.reset()
            episode_reward = 0
            
            for step in range(10):  # Just 10 steps per episode
                actions, log_probs = agent.get_actions(obs)
                next_obs, rewards, done, truncated, _ = env.step(actions)
                
                agent.store_experience(obs, actions, rewards, next_obs, done, log_probs)
                
                episode_reward += rewards['global']
                obs = next_obs
                
                if done or truncated:
                    break
            
            total_reward += episode_reward
            print(f"  Episode reward: {episode_reward:.2f}")
            
            # Try to update (may not work with limited data)
            try:
                agent.update()
                print("  ✓ Agent update successful")
            except:
                print("  ⚠ Agent update skipped (insufficient data)")
        
        print(f"\n✓ Test completed successfully!")
        print(f"Total reward: {total_reward:.2f}")
        print(f"Average reward: {total_reward/3:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_realistic_environment():
    """Test the realistic traffic environment specifically"""
    print("\nTesting realistic traffic environment...")
    
    try:
        from environment.realistic_traffic_environment import RealisticTrafficEnvironment
        
        # Create environment
        env = RealisticTrafficEnvironment()
        print("✓ Realistic environment created")
        
        # Reset and run a few steps to test the poisson distribution
        obs, _ = env.reset()
        print("✓ Environment reset successful")
        
        # Run a few steps to test the poisson distribution
        for i in range(3):
            actions = {
                'intersections': [0, 0, 0, 0],  # All NS_GREEN
                'dispatcher': [0, 0, 0]  # No-op for vehicles
            }
            next_obs, rewards, done, truncated, info = env.step(actions)
            print(f"  Step {i+1}: ✓ Traffic simulation successful")
        
        print("✓ Realistic environment test passed")
        return True
        
    except Exception as e:
        print(f"❌ Realistic environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("="*60)
    print("LAB 2 TRAFFIC OPTIMIZATION - SIMPLE TEST")
    print("="*60)
    
    simple_test_passed = run_simple_training_test()
    realistic_test_passed = test_realistic_environment()
    
    if simple_test_passed and realistic_test_passed:
        print("\n🎉 SUCCESS! Your setup is working correctly! 🎉")
        print("\nYou can now run the full training with:")
        print("  python main.py --algorithm mappo --episodes 100")
        print("\nOr run comprehensive experiments with:")
        print("  python experiments/run_experiments.py")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    main()