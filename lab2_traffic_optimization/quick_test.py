"""
Quick test to verify imports and basic functionality
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test all imports"""
    print("Testing imports...")
    
    try:
        from config.environment_config import (
            GRID_WIDTH, GRID_HEIGHT, NUM_INTERSECTIONS,
            INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM,
            INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
        )
        print("✓ Environment config imported")
    except Exception as e:
        print(f"✗ Environment config failed: {e}")
        return False
    
    try:
        from config.training_config import MAPPO_CONFIG
        print("✓ Training config imported")
    except Exception as e:
        print(f"✗ Training config failed: {e}")
        return False
    
    try:
        from environment.traffic_environment import TrafficEnvironment
        print("✓ Traffic environment imported")
    except Exception as e:
        print(f"✗ Traffic environment failed: {e}")
        return False
    
    try:
        from algorithms.mappo import MAPPO
        print("✓ MAPPO algorithm imported")
    except Exception as e:
        print(f"✗ MAPPO algorithm failed: {e}")
        return False
    
    try:
        from utils.visualization import TrafficVisualizer
        print("✓ Visualization utils imported")
    except Exception as e:
        print(f"✗ Visualization utils failed: {e}")
        return False
    
    try:
        from utils.metrics import MetricsTracker
        print("✓ Metrics utils imported")
    except Exception as e:
        print(f"✗ Metrics utils failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality"""
    print("\nTesting basic functionality...")
    
    try:
        # Import required modules
        from config.environment_config import (
            INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM,
            INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
        )
        from config.training_config import MAPPO_CONFIG
        from environment.traffic_environment import TrafficEnvironment
        from algorithms.mappo import MAPPO
        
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
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run quick tests"""
    print("="*50)
    print("QUICK TEST - Lab 2 Traffic Optimization")
    print("="*50)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed!")
        return False
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Functionality tests failed!")
        return False
    
    print("\n" + "="*50)
    print("🎉 ALL TESTS PASSED! 🎉")
    print("="*50)
    print("\nYour setup is working correctly!")
    print("You can now run:")
    print("  python main.py --algorithm mappo --episodes 100")
    
    return True

if __name__ == "__main__":
    main()