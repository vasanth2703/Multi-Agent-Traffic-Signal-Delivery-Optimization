"""
Debug training to see what's happening with episode termination
"""

import sys
import os
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.environment_config import *
from config.training_config import *
from environment.traffic_environment import TrafficEnvironment
from algorithms.mappo import MAPPO

def debug_single_episode():
    """Debug a single episode to see what's happening"""
    
    print("Debugging single episode...")
    
    # Create environment and agent
    env = TrafficEnvironment()
    
    obs_dims = {
        'intersections': INTERSECTION_OBS_DIM,
        'dispatcher': DISPATCHER_OBS_DIM
    }
    
    action_dims = {
        'intersections': INTERSECTION_ACTION_SPACE,
        'dispatcher': DISPATCHER_ACTION_SPACE
    }
    
    agent = MAPPO(obs_dims, action_dims)
    
    # Reset environment
    obs, info = env.reset()
    print(f"Episode started. Current step: {env.current_step}")
    
    episode_reward = 0
    step_count = 0
    
    for step in range(20):  # Debug first 20 steps
        print(f"\n--- Step {step + 1} ---")
        print(f"Environment current_step: {env.current_step}")
        
        # Get actions
        actions, log_probs = agent.get_actions(obs)
        print(f"Actions: {actions}")
        
        # Execute step
        next_obs, rewards, done, truncated, info = env.step(actions)
        
        print(f"Rewards: {rewards}")
        print(f"Done: {done}, Truncated: {truncated}")
        print(f"Environment current_step after step: {env.current_step}")
        
        episode_reward += rewards['global']
        step_count += 1
        obs = next_obs
        
        if done or truncated:
            print(f"Episode terminated after {step_count} steps")
            print(f"Final reward: {episode_reward}")
            break
    
    if not (done or truncated):
        print(f"Debug completed after {step_count} steps (episode still running)")
        print(f"Current reward: {episode_reward}")

def debug_multiple_episodes():
    """Debug multiple episodes"""
    
    print("\nDebugging multiple episodes...")
    
    # Create environment and agent
    env = TrafficEnvironment()
    
    obs_dims = {
        'intersections': INTERSECTION_OBS_DIM,
        'dispatcher': DISPATCHER_OBS_DIM
    }
    
    action_dims = {
        'intersections': INTERSECTION_ACTION_SPACE,
        'dispatcher': DISPATCHER_ACTION_SPACE
    }
    
    agent = MAPPO(obs_dims, action_dims)
    
    for episode in range(3):
        print(f"\n=== Episode {episode + 1} ===")
        
        obs, info = env.reset()
        episode_reward = 0
        step_count = 0
        
        # Run episode with step limit for debugging
        for step in range(10):  # Limit to 10 steps for debugging
            actions, log_probs = agent.get_actions(obs)
            next_obs, rewards, done, truncated, info = env.step(actions)
            
            episode_reward += rewards['global']
            step_count += 1
            obs = next_obs
            
            if done or truncated:
                print(f"Episode {episode + 1} terminated after {step_count} steps")
                break
        
        if not (done or truncated):
            print(f"Episode {episode + 1} ran for {step_count} steps (debug limit reached)")
        
        print(f"Episode {episode + 1} reward: {episode_reward:.2f}")

def main():
    print("="*60)
    print("DEBUG TRAINING - Lab 2 Traffic Optimization")
    print("="*60)
    
    # Debug single episode
    debug_single_episode()
    
    # Debug multiple episodes
    debug_multiple_episodes()
    
    print("\n" + "="*60)
    print("DEBUG COMPLETED")
    print("="*60)

if __name__ == "__main__":
    main()