"""
Simple test for the new realistic traffic environment
"""

import sys
import os
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("Testing new realistic traffic environment...")
    
    try:
        # Import the environment
        from environment.realistic_traffic_environment import RealisticTrafficEnvironment
        print("✓ Environment imported successfully")
        
        # Create environment
        env = RealisticTrafficEnvironment()
        print("✓ Environment created successfully")
        
        # Test reset
        obs, info = env.reset()
        print("✓ Environment reset successful")
        print(f"  Observation shapes: intersections={obs['intersections'].shape}, dispatcher={obs['dispatcher'].shape}")
        
        # Test a few steps
        rewards_seen = []
        
        for step in range(5):
            # Create random actions
            actions = {
                'intersections': [0, 1, 2, 3],  # Simple actions
                'dispatcher': 0
            }
            
            obs, rewards, done, truncated, info = env.step(actions)
            reward = rewards['global']
            rewards_seen.append(reward)
            
            print(f"  Step {step + 1}: Reward={reward:.2f}, "
                  f"Delay={info.get('total_delay', 0):.1f}, "
                  f"Vehicles={info.get('active_vehicles', 0)}")
        
        print("✓ Environment steps completed successfully")
        print(f"  Rewards seen: {[f'{r:.2f}' for r in rewards_seen]}")
        
        # Check if rewards are reasonable
        if all(-200 < r < 50 for r in rewards_seen):
            print("✓ Rewards are in reasonable range")
        else:
            print("⚠ Rewards might be outside expected range")
        
        # Check if rewards vary
        if len(set([round(r, 1) for r in rewards_seen])) > 1:
            print("✓ Rewards are varying (good for learning)")
        else:
            print("⚠ Rewards are not varying much")
        
        print("\n🎉 New environment test PASSED! 🎉")
        print("You can now run: python main.py --algorithm mappo --episodes 10")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    main()