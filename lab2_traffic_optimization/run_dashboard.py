#!/usr/bin/env python3
"""
Run Traffic Optimization Dashboard

This script launches a web server to display the traffic optimization dashboard.
"""

import os
import sys
import argparse

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from visualization.serve_dashboard import main as serve_dashboard


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Run traffic optimization dashboard")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to run the dashboard server on")
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_args()
    
    print("Starting Traffic Optimization Dashboard...")
    print(f"Dashboard will be available at http://localhost:{args.port}/dashboard.html")
    
    # Run the dashboard server
    serve_dashboard()


if __name__ == "__main__":
    main()