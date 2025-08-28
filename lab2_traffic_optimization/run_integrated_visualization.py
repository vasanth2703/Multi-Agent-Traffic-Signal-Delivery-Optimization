import os
import sys
import subprocess

def main():
    """Run the integrated visualization"""
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "integrated_visualization.py")
    
    # Run the integrated visualization script
    try:
        subprocess.run([sys.executable, script_path], check=True)
    except KeyboardInterrupt:
        print("\nVisualization stopped by user.")
    except subprocess.CalledProcessError as e:
        print(f"\nError running visualization: {e}")

if __name__ == "__main__":
    main()