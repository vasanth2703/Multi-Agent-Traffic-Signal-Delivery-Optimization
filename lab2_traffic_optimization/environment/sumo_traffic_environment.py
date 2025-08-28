"""
SUMO-based traffic environment for more realistic simulation
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Any
import random

# Try to import SUMO, fall back to simplified simulation if not available
try:
    import traci
    import sumolib
    SUMO_AVAILABLE = True
except ImportError:
    SUMO_AVAILABLE = False
    print("SUMO not available, using simplified simulation")

try:
    from ..config.environment_config import *
except ImportError:
    # Fallback for when running as script
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config.environment_config import *


class SUMOTrafficEnvironment(gym.Env):
    """
    SUMO-based traffic environment with realistic traffic patterns
    """
    
    def __init__(self, use_sumo=True, config: Dict = None):
        super().__init__()
        
        self.config = config or {}
        self.use_sumo = use_sumo and SUMO_AVAILABLE
        
        if self.use_sumo:
            self._init_sumo()
        else:
            self._init_simplified()
        
        # Common initialization
        self.current_step = 0
        self.episode_length = 1000
        
        # Traffic metrics
        self.total_waiting_time = 0
        self.total_vehicles_served = 0
        self.total_fuel_consumption = 0
        
        # Define action and observation spaces
        self._setup_spaces()
        
    def _init_sumo(self):
        """Initialize SUMO simulation"""
        # This would set up SUMO configuration files
        # For now, we'll use the simplified version
        self.use_sumo = False
        self._init_simplified()
        
    def _init_simplified(self):
        """Initialize simplified traffic simulation with realistic congestion"""
        self.grid_size = 5
        self.intersections = self._create_intersections()
        self.vehicles = []
        self.max_vehicles = 50  # Increased for more congestion
        
        # Traffic patterns - create rush hour effects
        self.traffic_patterns = {
            'morning_rush': {'spawn_rate': 0.8, 'peak_hours': [7, 9]},
            'evening_rush': {'spawn_rate': 0.7, 'peak_hours': [17, 19]},
            'normal': {'spawn_rate': 0.3, 'peak_hours': []},
            'night': {'spawn_rate': 0.1, 'peak_hours': []}
        }
        
        self.current_pattern = 'normal'
        
    def _create_intersections(self):
        """Create intersection controllers"""
        intersections = []
        positions = [(1, 1), (1, 3), (3, 1), (3, 3)]
        
        for i, pos in enumerate(positions):
            intersection = {
                'id': i,
                'position': pos,
                'current_phase': 0,  # 0: NS green, 1: EW green, 2: all red
                'phase_duration': 30,
                'time_in_phase': 0,
                'queue_lengths': {'north': 0, 'south': 0, 'east': 0, 'west': 0},
                'total_waiting': 0
            }
            intersections.append(intersection)
            
        return intersections
        
    def _setup_spaces(self):
        """Setup action and observation spaces"""
        # Observation: queue lengths, phase info, traffic density
        obs_dim = len(self.intersections) * 8  # 4 queues + 4 other features per intersection
        
        self.observation_space = spaces.Box(
            low=0, high=100, shape=(obs_dim,), dtype=np.float32
        )
        
        # Action: phase selection for each intersection
        self.action_space = spaces.MultiDiscrete([3] * len(self.intersections))
        
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.vehicles = []
        self.total_waiting_time = 0
        self.total_vehicles_served = 0
        self.total_fuel_consumption = 0
        
        # Reset intersections
        for intersection in self.intersections:
            intersection['current_phase'] = 0
            intersection['time_in_phase'] = 0
            intersection['queue_lengths'] = {'north': 0, 'south': 0, 'east': 0, 'west': 0}
            intersection['total_waiting'] = 0
            
        # Set initial traffic pattern
        self._update_traffic_pattern()
        
        return self._get_observation(), {}
        
    def step(self, actions):
        """Execute one simulation step"""
        self.current_step += 1
        
        # Update traffic pattern based on time
        self._update_traffic_pattern()
        
        # Execute intersection actions
        self._execute_intersection_actions(actions)
        
        # Simulate traffic flow
        self._simulate_traffic_flow()
        
        # Spawn new vehicles based on current pattern
        self._spawn_vehicles()
        
        # Calculate rewards
        rewards = self._calculate_rewards()
        
        # Check termination
        done = self.current_step >= self.episode_length
        truncated = False
        
        return self._get_observation(), rewards, done, truncated, self._get_info()
        
    def _update_traffic_pattern(self):
        """Update traffic pattern based on simulation time"""
        # Simulate time of day (map steps to hours)
        hour_of_day = (self.current_step // 100) % 24
        
        if 7 <= hour_of_day <= 9:
            self.current_pattern = 'morning_rush'
        elif 17 <= hour_of_day <= 19:
            self.current_pattern = 'evening_rush'
        elif 22 <= hour_of_day or hour_of_day <= 6:
            self.current_pattern = 'night'
        else:
            self.current_pattern = 'normal'
            
    def _execute_intersection_actions(self, actions):
        """Execute traffic signal actions"""
        for i, action in enumerate(actions):
            intersection = self.intersections[i]
            
            # Update phase timing
            intersection['time_in_phase'] += 1
            
            # Change phase if action is different or minimum time elapsed
            if (action != intersection['current_phase'] and 
                intersection['time_in_phase'] >= 10):  # Minimum 10 steps
                
                intersection['current_phase'] = action
                intersection['time_in_phase'] = 0
                
    def _simulate_traffic_flow(self):
        """Simulate realistic traffic flow with congestion"""
        
        # Move vehicles through intersections based on signal states
        for intersection in self.intersections:
            self._process_intersection_traffic(intersection)
            
        # Update vehicle positions and waiting times
        for vehicle in self.vehicles[:]:
            self._update_vehicle(vehicle)
            
        # Remove vehicles that reached destination
        self.vehicles = [v for v in self.vehicles if not v.get('completed', False)]
        
    def _process_intersection_traffic(self, intersection):
        """Process traffic at an intersection"""
        pos = intersection['position']
        phase = intersection['current_phase']
        
        # Count vehicles approaching intersection
        approaching_vehicles = {
            'north': random.randint(0, 8),
            'south': random.randint(0, 8),
            'east': random.randint(0, 8),
            'west': random.randint(0, 8)
        }
        
        # Update queue lengths based on signal phase
        if phase == 0:  # North-South green
            # Vehicles can pass from north and south
            served_ns = min(approaching_vehicles['north'] + approaching_vehicles['south'], 6)
            intersection['queue_lengths']['north'] = max(0, approaching_vehicles['north'] - 3)
            intersection['queue_lengths']['south'] = max(0, approaching_vehicles['south'] - 3)
            
            # East-West vehicles must wait
            intersection['queue_lengths']['east'] += approaching_vehicles['east']
            intersection['queue_lengths']['west'] += approaching_vehicles['west']
            
            self.total_vehicles_served += served_ns
            
        elif phase == 1:  # East-West green
            # Vehicles can pass from east and west
            served_ew = min(approaching_vehicles['east'] + approaching_vehicles['west'], 6)
            intersection['queue_lengths']['east'] = max(0, approaching_vehicles['east'] - 3)
            intersection['queue_lengths']['west'] = max(0, approaching_vehicles['west'] - 3)
            
            # North-South vehicles must wait
            intersection['queue_lengths']['north'] += approaching_vehicles['north']
            intersection['queue_lengths']['south'] += approaching_vehicles['south']
            
            self.total_vehicles_served += served_ew
            
        else:  # All red
            # All vehicles must wait
            for direction in intersection['queue_lengths']:
                intersection['queue_lengths'][direction] += approaching_vehicles[direction]
        
        # Cap queue lengths to prevent unrealistic buildup
        for direction in intersection['queue_lengths']:
            intersection['queue_lengths'][direction] = min(
                intersection['queue_lengths'][direction], 20
            )
            
        # Calculate waiting time
        total_waiting = sum(intersection['queue_lengths'].values())
        intersection['total_waiting'] += total_waiting
        self.total_waiting_time += total_waiting
        
    def _spawn_vehicles(self):
        """Spawn vehicles based on current traffic pattern"""
        pattern = self.traffic_patterns[self.current_pattern]
        spawn_rate = pattern['spawn_rate']
        
        # Add randomness to spawn rate
        actual_spawn_rate = spawn_rate * (0.8 + 0.4 * random.random())
        
        if random.random() < actual_spawn_rate and len(self.vehicles) < self.max_vehicles:
            vehicle = {
                'id': len(self.vehicles),
                'spawn_time': self.current_step,
                'waiting_time': 0,
                'fuel_consumed': 0,
                'completed': False
            }
            self.vehicles.append(vehicle)
            
    def _update_vehicle(self, vehicle):
        """Update individual vehicle state"""
        # Simple vehicle lifecycle
        age = self.current_step - vehicle['spawn_time']
        
        if age > 50:  # Vehicle completes journey
            vehicle['completed'] = True
            self.total_vehicles_served += 1
        else:
            # Vehicle is waiting/moving
            if random.random() < 0.3:  # 30% chance of waiting
                vehicle['waiting_time'] += 1
                vehicle['fuel_consumed'] += 0.2  # Idling fuel consumption
            else:
                vehicle['fuel_consumed'] += 0.1  # Moving fuel consumption
                
        self.total_fuel_consumption += vehicle['fuel_consumed']
        
    def _calculate_rewards(self):
        """Calculate rewards based on traffic performance"""
        
        # Normalize metrics
        avg_waiting_time = self.total_waiting_time / max(1, len(self.vehicles))
        throughput_rate = self.total_vehicles_served / max(1, self.current_step)
        fuel_efficiency = self.total_fuel_consumption / max(1, self.total_vehicles_served)
        
        # Calculate reward components
        waiting_penalty = -avg_waiting_time * 0.1
        throughput_reward = throughput_rate * 10
        fuel_penalty = -fuel_efficiency * 0.5
        
        # Base reward to make values more reasonable
        base_reward = -100
        
        total_reward = base_reward + waiting_penalty + throughput_reward + fuel_penalty
        
        return {
            'total_reward': total_reward,
            'waiting_penalty': waiting_penalty,
            'throughput_reward': throughput_reward,
            'fuel_penalty': fuel_penalty,
            'avg_waiting_time': avg_waiting_time,
            'throughput_rate': throughput_rate
        }
        
    def _get_observation(self):
        """Get current observation"""
        obs = []
        
        for intersection in self.intersections:
            # Queue lengths (4 values)
            obs.extend(list(intersection['queue_lengths'].values()))
            
            # Current phase (1 value)
            obs.append(intersection['current_phase'])
            
            # Time in current phase (1 value)
            obs.append(intersection['time_in_phase'] / 100.0)  # Normalized
            
            # Total waiting at this intersection (1 value)
            obs.append(intersection['total_waiting'] / 1000.0)  # Normalized
            
            # Traffic pattern indicator (1 value)
            pattern_encoding = {
                'night': 0.0, 'normal': 0.33, 'morning_rush': 0.66, 'evening_rush': 1.0
            }
            obs.append(pattern_encoding[self.current_pattern])
            
        return np.array(obs, dtype=np.float32)
        
    def _get_info(self):
        """Get additional information"""
        return {
            'total_waiting_time': self.total_waiting_time,
            'total_vehicles_served': self.total_vehicles_served,
            'total_fuel_consumption': self.total_fuel_consumption,
            'current_pattern': self.current_pattern,
            'active_vehicles': len(self.vehicles)
        }
        
    def render(self, mode='human'):
        """Render the environment"""
        if mode == 'human':
            print(f"Step: {self.current_step}, Pattern: {self.current_pattern}")
            print(f"Vehicles: {len(self.vehicles)}, Served: {self.total_vehicles_served}")
            print(f"Total waiting: {self.total_waiting_time:.1f}")
            
            for i, intersection in enumerate(self.intersections):
                queues = intersection['queue_lengths']
                phase = intersection['current_phase']
                print(f"  Int {i}: Phase {phase}, Queues: N={queues['north']}, "
                      f"S={queues['south']}, E={queues['east']}, W={queues['west']}")
            print("-" * 50)