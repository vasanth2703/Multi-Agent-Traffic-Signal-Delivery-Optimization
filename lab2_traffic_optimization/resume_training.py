"""
Resume training script for Lab 2 Traffic Optimization
"""

import sys
import os
import argparse

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import main as run_main

def main():
    """Resume training with proper directory setup"""
    
    # Create directories first
    os.makedirs('./models', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)
    
    print("Directories created successfully!")
    print("Resuming training...")
    
    # Run the main training
    run_main()

if __name__ == "__main__":
    main()