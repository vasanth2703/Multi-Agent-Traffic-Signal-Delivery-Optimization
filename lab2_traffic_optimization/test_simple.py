"""
Very simple test - just imports and basic creation
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("Testing Lab 2 Traffic Optimization...")
    
    try:
        print("1. Testing config imports...")
        from config.environment_config import INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM
        from config.environment_config import INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
        print("   ✓ Environment config imported")
        
        from config.training_config import MAPPO_CONFIG
        print("   ✓ Training config imported")
        
        print("2. Testing environment import...")
        from environment.traffic_environment import TrafficEnvironment
        print("   ✓ Traffic environment imported")
        
        print("3. Testing algorithm import...")
        from algorithms.mappo import MAPPO
        print("   ✓ MAPPO algorithm imported")
        
        print("4. Creating environment...")
        env = TrafficEnvironment()
        print("   ✓ Environment created")
        
        print("5. Creating agent...")
        obs_dims = {
            'intersections': INTERSECTION_OBS_DIM,
            'dispatcher': DISPATCHER_OBS_DIM
        }
        action_dims = {
            'intersections': INTERSECTION_ACTION_SPACE,
            'dispatcher': DISPATCHER_ACTION_SPACE
        }
        agent = MAPPO(obs_dims, action_dims)
        print("   ✓ MAPPO agent created")
        
        print("6. Testing environment reset...")
        obs, info = env.reset()
        print("   ✓ Environment reset successful")
        
        print("7. Testing action generation...")
        actions, log_probs = agent.get_actions(obs)
        print("   ✓ Actions generated successfully")
        
        print("\n🎉 ALL TESTS PASSED! 🎉")
        print("\nYour setup is working correctly!")
        print("You can now run: python main.py --algorithm mappo --episodes 100")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed at step: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    main()