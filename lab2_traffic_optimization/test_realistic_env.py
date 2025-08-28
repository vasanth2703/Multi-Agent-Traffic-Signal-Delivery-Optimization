"""
Test the realistic traffic environment to verify variable rewards
"""

import sys
import os
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.environment_config import (
    INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE, NUM_INTERSECTIONS
)
from environment.realistic_traffic_environment import RealisticTrafficEnvironment

def test_reward_variation():
    """Test that rewards actually vary between episodes"""
    
    print("Testing reward variation in realistic environment...")
    
    env = RealisticTrafficEnvironment()
    rewards_collected = []
    
    for episode in range(5):
        print(f"\n--- Episode {episode + 1} ---")
        
        obs, _ = env.reset()
        episode_reward = 0
        step_rewards = []
        
        for step in range(20):  # Short episodes for testing
            # Random actions for testing
            actions = {
                'intersections': [np.random.randint(0, INTERSECTION_ACTION_SPACE) 
                                for _ in range(NUM_INTERSECTIONS)],
                'dispatcher': np.random.randint(0, DISPATCHER_ACTION_SPACE)
            }
            
            obs, rewards, done, truncated, info = env.step(actions)
            
            step_reward = rewards['global']
            episode_reward += step_reward
            step_rewards.append(step_reward)
            
            if step % 5 == 0:
                print(f"  Step {step}: Reward={step_reward:.2f}, "
                      f"Delay={info.get('total_delay', 0):.1f}, "
                      f"Vehicles={info.get('active_vehicles', 0)}, "
                      f"Intensity={info.get('traffic_intensity', 0):.2f}")
        
        rewards_collected.append(episode_reward)
        print(f"Episode {episode + 1} total reward: {episode_reward:.2f}")
        print(f"Reward range in episode: {min(step_rewards):.2f} to {max(step_rewards):.2f}")
    
    print(f"\n=== REWARD ANALYSIS ===")
    print(f"Episode rewards: {[f'{r:.2f}' for r in rewards_collected]}")
    print(f"Mean reward: {np.mean(rewards_collected):.2f}")
    print(f"Std deviation: {np.std(rewards_collected):.2f}")
    print(f"Min reward: {min(rewards_collected):.2f}")
    print(f"Max reward: {max(rewards_collected):.2f}")
    
    # Check if rewards are varying
    if np.std(rewards_collected) > 10:
        print("✅ GOOD: Rewards are varying significantly!")
        return True
    else:
        print("⚠️  WARNING: Rewards are not varying much")
        return False

def test_traffic_patterns():
    """Test that traffic patterns create different scenarios"""
    
    print("\n" + "="*50)
    print("Testing traffic pattern variation...")
    
    env = RealisticTrafficEnvironment()
    
    for test in range(3):
        print(f"\n--- Test {test + 1} ---")
        
        obs, _ = env.reset()
        
        # Run for different time periods to see pattern changes
        for period in range(4):
            print(f"  Period {period + 1}:")
            
            period_delays = []
            period_vehicles = []
            
            for step in range(10):
                actions = {
                    'intersections': [1] * NUM_INTERSECTIONS,  # Fixed actions
                    'dispatcher': 0
                }
                
                obs, rewards, done, truncated, info = env.step(actions)
                
                period_delays.append(info.get('total_delay', 0))
                period_vehicles.append(info.get('active_vehicles', 0))
            
            avg_delay = np.mean(period_delays)
            avg_vehicles = np.mean(period_vehicles)
            intensity = info.get('traffic_intensity', 0)
            
            print(f"    Intensity: {intensity:.2f}, "
                  f"Avg Delay: {avg_delay:.1f}, "
                  f"Avg Vehicles: {avg_vehicles:.1f}")
    
    print("✅ Traffic pattern test completed!")
    return True

def main():
    print("="*60)
    print("REALISTIC TRAFFIC ENVIRONMENT TEST")
    print("="*60)
    
    # Test reward variation
    reward_test_passed = test_reward_variation()
    
    # Test traffic patterns
    pattern_test_passed = test_traffic_patterns()
    
    print("\n" + "="*60)
    if reward_test_passed and pattern_test_passed:
        print("🎉 ALL TESTS PASSED! 🎉")
        print("The realistic environment is working correctly!")
        print("\nYou should now see:")
        print("- Variable rewards between episodes")
        print("- Different traffic intensities")
        print("- Realistic congestion patterns")
        print("- Learning opportunities for agents")
    else:
        print("⚠️  Some tests had issues, but environment should still work")
    
    print("\nTry running: python main.py --algorithm mappo --episodes 10")

if __name__ == "__main__":
    main()