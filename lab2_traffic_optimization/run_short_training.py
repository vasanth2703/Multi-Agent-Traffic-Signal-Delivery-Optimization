"""
Run short training session for testing
"""

import sys
import os
import subprocess

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    """Run short training session"""
    
    # Create directories first
    os.makedirs('./models', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)
    
    print("="*60)
    print("LAB 2 TRAFFIC OPTIMIZATION - SHORT TRAINING TEST")
    print("="*60)
    print("Running 50 episodes for testing...")
    print("This should take about 2-3 minutes.")
    print()
    
    # Run training with fewer episodes
    cmd = [
        sys.executable, "main.py",
        "--algorithm", "mappo",
        "--episodes", "50",
        "--eval_freq", "10",
        "--save_dir", "./models",
        "--log_dir", "./logs"
    ]
    
    try:
        result = subprocess.run(cmd, check=True)
        print("\n" + "="*60)
        print("🎉 SHORT TRAINING COMPLETED SUCCESSFULLY! 🎉")
        print("="*60)
        print("\nYou can now run longer training:")
        print("  python main.py --algorithm mappo --episodes 1000")
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with error: {e}")
        print("Check the error messages above for details.")
        
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
        print("You can resume with: python main.py --algorithm mappo --episodes 1000")

if __name__ == "__main__":
    main()