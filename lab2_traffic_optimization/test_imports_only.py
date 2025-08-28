"""
Test only imports to verify the fixes
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("Testing imports...")
    
    try:
        print("1. Testing config imports...")
        from config.environment_config import (
            GRID_WIDTH, GRID_HEIGHT, NUM_INTERSECTIONS, 
            INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM,
            INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
        )
        from config.training_config import MAPPO_CONFIG
        print("   ✓ Config imports successful")
        
        print("2. Testing environment imports...")
        from environment.traffic_environment import TrafficEnvironment
        print("   ✓ Environment imports successful")
        
        print("3. Testing algorithm imports...")
        from algorithms.mappo import MAPPO
        print("   ✓ MAPPO import successful")
        
        print("4. Testing utility imports...")
        from utils.visualization import TrafficVisualizer
        from utils.metrics import MetricsTracker
        print("   ✓ Utility imports successful")
        
        print("\n🎉 ALL IMPORTS SUCCESSFUL! 🎉")
        print("\nConfiguration check:")
        print(f"   Grid size: {GRID_WIDTH}x{GRID_HEIGHT}")
        print(f"   Intersections: {NUM_INTERSECTIONS}")
        print(f"   Intersection action space: {INTERSECTION_ACTION_SPACE}")
        print(f"   Dispatcher action space: {DISPATCHER_ACTION_SPACE}")
        
        return True
        
    except Exception as e:
        print(f"❌ Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    main()