"""
Test to verify all episodes are running
"""

import sys
import os
import subprocess

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    """Test with very few episodes"""
    
    # Create directories first
    os.makedirs('./models', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)
    
    print("Testing episode execution...")
    print("Running 5 episodes with eval_freq=2")
    print()
    
    # Run training with very few episodes and frequent evaluation
    cmd = [
        sys.executable, "main.py",
        "--algorithm", "mappo",
        "--episodes", "5",
        "--eval_freq", "2",  # Evaluate every 2 episodes
        "--save_dir", "./models",
        "--log_dir", "./logs"
    ]
    
    try:
        result = subprocess.run(cmd, check=True)
        print("\n✅ Test completed successfully!")
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Test failed: {e}")
        
    except KeyboardInterrupt:
        print("\n⚠ Test interrupted by user.")

if __name__ == "__main__":
    main()