"""
Realistic traffic environment with proper congestion and variable rewards
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Any
import random
import networkx as nx

try:
    from ..config.environment_config import *
except ImportError:
    # Fallback for when running as script
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config.environment_config import *


class RealisticTrafficEnvironment(gym.Env):
    """
    Realistic traffic environment that creates actual congestion and learning opportunities
    """
    
    def __init__(self, config: Dict = None):
        super().__init__()
        
        self.config = config or {}
        self.grid_width = GRID_WIDTH
        self.grid_height = GRID_HEIGHT
        
        # Initialize components
        self._create_road_network()
        self.intersections = self._create_intersections()
        
        # Traffic state
        self.current_step = 0
        self.vehicles = []
        self.max_vehicles = 30  # Limit for congestion
        
        # Performance tracking
        self.total_delay = 0
        self.total_throughput = 0
        self.total_fuel = 0
        
        # Traffic patterns (creates variability)
        self.traffic_intensity = 0.5  # Will vary over time
        self.congestion_points = [(1, 1), (3, 3)]  # High traffic areas
        
        # Define spaces
        self._setup_spaces()
        
    def _create_road_network(self):
        """Create road network with capacity constraints"""
        self.road_network = nx.grid_2d_graph(self.grid_width, self.grid_height)
        
        # Add realistic edge attributes
        for edge in self.road_network.edges():
            self.road_network.edges[edge]['capacity'] = random.randint(3, 8)
            self.road_network.edges[edge]['current_load'] = 0
            self.road_network.edges[edge]['speed_limit'] = 1.0
            
    def _create_intersections(self):
        """Create intersection agents"""
        intersections = []
        positions = [(1, 1), (1, 3), (3, 1), (3, 3)]
        
        for i, pos in enumerate(positions):
            intersection = {
                'id': i,
                'position': pos,
                'current_phase': 'NS_GREEN',
                'phase_timer': 0,
                'phase_duration': 20,
                'queues': {'north': 0, 'south': 0, 'east': 0, 'west': 0},
                'total_delay': 0,
                'vehicles_served': 0
            }
            intersections.append(intersection)
            
        return intersections
        
    def _setup_spaces(self):
        """Setup observation and action spaces"""
        # Multi-agent observation space
        self.observation_space = spaces.Dict({
            'intersections': spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(len(self.intersections), INTERSECTION_OBS_DIM),
                dtype=np.float32
            ),
            'dispatcher': spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(DISPATCHER_OBS_DIM,),
                dtype=np.float32
            )
        })
        
        # Multi-agent action space
        self.action_space = spaces.Dict({
            'intersections': spaces.MultiDiscrete([INTERSECTION_ACTION_SPACE] * len(self.intersections)),
            'dispatcher': spaces.Discrete(DISPATCHER_ACTION_SPACE)
        })
        
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.vehicles = []
        self.total_delay = 0
        self.total_throughput = 0
        self.total_fuel = 0
        
        # Reset intersections
        for intersection in self.intersections:
            intersection['current_phase'] = 'NS_GREEN'
            intersection['phase_timer'] = 0
            intersection['queues'] = {'north': 0, 'south': 0, 'east': 0, 'west': 0}
            intersection['total_delay'] = 0
            intersection['vehicles_served'] = 0
            
        # Reset road network
        for edge in self.road_network.edges():
            self.road_network.edges[edge]['current_load'] = 0
            
        # Set initial traffic intensity
        self.traffic_intensity = 0.3 + 0.4 * random.random()  # 0.3 to 0.7
        
        return self._get_observations(), {}
        
    def step(self, actions: Dict):
        """Execute one environment step"""
        self.current_step += 1
        
        # Update traffic intensity (creates variation)
        self._update_traffic_intensity()
        
        # Execute intersection actions
        self._execute_intersection_actions(actions['intersections'])
        
        # Simulate traffic flow
        self._simulate_traffic_flow()
        
        # Spawn vehicles based on intensity
        self._spawn_vehicles()
        
        # Update delivery system (simplified)
        self._update_delivery_system()
        
        # Calculate rewards
        rewards = self._calculate_rewards()
        
        # Check termination
        done = self.current_step >= 1000
        
        return self._get_observations(), rewards, done, done, self._get_info()
        
    def _update_traffic_intensity(self):
        """Update traffic intensity to create variation"""
        # Create rush hour patterns
        time_factor = (self.current_step % 200) / 200.0  # Cycle every 200 steps
        
        if 0.2 <= time_factor <= 0.4 or 0.7 <= time_factor <= 0.9:
            # Rush hours - higher intensity
            target_intensity = 0.6 + 0.3 * random.random()
        else:
            # Normal hours - lower intensity
            target_intensity = 0.2 + 0.3 * random.random()
            
        # Smooth transition
        self.traffic_intensity = 0.9 * self.traffic_intensity + 0.1 * target_intensity
        
    def _execute_intersection_actions(self, actions):
        """Execute intersection signal actions"""
        for i, action in enumerate(actions):
            intersection = self.intersections[i]
            
            # Decode action (phase and duration)
            phase_idx = action // len(PHASE_DURATIONS)
            duration_idx = action % len(PHASE_DURATIONS)
            
            new_phase = SIGNAL_PHASES[phase_idx]
            new_duration = PHASE_DURATIONS[duration_idx]
            
            # Update intersection state
            intersection['phase_timer'] += 1
            
            if (intersection['phase_timer'] >= intersection['phase_duration'] or 
                new_phase != intersection['current_phase']):
                
                intersection['current_phase'] = new_phase
                intersection['phase_duration'] = new_duration
                intersection['phase_timer'] = 0
                
    def _simulate_traffic_flow(self):
        """Simulate realistic traffic flow with congestion"""
        
        # Process each intersection
        for intersection in self.intersections:
            self._process_intersection_traffic(intersection)
            
        # Update vehicle states
        for vehicle in self.vehicles[:]:
            self._update_vehicle_state(vehicle)
            
        # Remove completed vehicles
        completed = [v for v in self.vehicles if v.get('completed', False)]
        self.total_throughput += len(completed)
        self.vehicles = [v for v in self.vehicles if not v.get('completed', False)]
        
    def _process_intersection_traffic(self, intersection):
        """Process traffic at intersection with realistic delays"""
        pos = intersection['position']
        phase = intersection['current_phase']
        
        # Calculate approaching vehicles (based on nearby traffic)
        base_traffic = 2 + int(self.traffic_intensity * 8)
        
        # Add congestion at specific points
        if pos in self.congestion_points:
            base_traffic = int(base_traffic * 1.5)
            
        # Distribute traffic by direction
        approaching = {
            'north': np.random.poisson(base_traffic * 0.25),
            'south': np.random.poisson(base_traffic * 0.25),
            'east': np.random.poisson(base_traffic * 0.25),
            'west': np.random.poisson(base_traffic * 0.25)
        }
        
        # Process traffic based on signal phase
        if phase == 'NS_GREEN':
            # North-South can move
            served_ns = min(approaching['north'] + approaching['south'], 5)
            intersection['queues']['north'] = max(0, 
                intersection['queues']['north'] + approaching['north'] - 3)
            intersection['queues']['south'] = max(0, 
                intersection['queues']['south'] + approaching['south'] - 2)
            
            # East-West must wait (creates delays)
            intersection['queues']['east'] += approaching['east']
            intersection['queues']['west'] += approaching['west']
            
            intersection['vehicles_served'] += served_ns
            
        elif phase == 'EW_GREEN':
            # East-West can move
            served_ew = min(approaching['east'] + approaching['west'], 5)
            intersection['queues']['east'] = max(0, 
                intersection['queues']['east'] + approaching['east'] - 3)
            intersection['queues']['west'] = max(0, 
                intersection['queues']['west'] + approaching['west'] - 2)
            
            # North-South must wait (creates delays)
            intersection['queues']['north'] += approaching['north']
            intersection['queues']['south'] += approaching['south']
            
            intersection['vehicles_served'] += served_ew
            
        else:  # ALL_RED
            # Everyone waits (maximum delays)
            for direction in intersection['queues']:
                intersection['queues'][direction] += approaching[direction]
        
        # Cap queues and calculate delays
        total_waiting = 0
        for direction in intersection['queues']:
            intersection['queues'][direction] = min(intersection['queues'][direction], 15)
            total_waiting += intersection['queues'][direction]
            
        intersection['total_delay'] += total_waiting
        self.total_delay += total_waiting
        
    def _spawn_vehicles(self):
        """Spawn vehicles based on traffic intensity"""
        spawn_probability = self.traffic_intensity * 0.8
        
        if random.random() < spawn_probability and len(self.vehicles) < self.max_vehicles:
            vehicle = {
                'id': len(self.vehicles),
                'spawn_time': self.current_step,
                'position': random.choice([(0, 0), (0, 4), (4, 0), (4, 4)]),
                'destination': random.choice([(0, 0), (0, 4), (4, 0), (4, 4)]),
                'wait_time': 0,
                'fuel_consumed': 0,
                'completed': False
            }
            
            # Ensure different start and destination
            while vehicle['position'] == vehicle['destination']:
                vehicle['destination'] = random.choice([(0, 0), (0, 4), (4, 0), (4, 4)])
                
            self.vehicles.append(vehicle)
            
    def _update_vehicle_state(self, vehicle):
        """Update individual vehicle state"""
        age = self.current_step - vehicle['spawn_time']
        
        # Vehicle completion based on age and congestion
        completion_probability = min(0.02 * age, 0.8)  # Higher chance as vehicle ages
        
        if random.random() < completion_probability:
            vehicle['completed'] = True
        else:
            # Vehicle is still traveling
            if random.random() < 0.4:  # 40% chance of waiting
                vehicle['wait_time'] += 1
                vehicle['fuel_consumed'] += 0.3  # Idling
            else:
                vehicle['fuel_consumed'] += 0.1  # Moving
                
        self.total_fuel += vehicle['fuel_consumed']
        
    def _update_delivery_system(self):
        """Simplified delivery system update"""
        # This is a placeholder for the delivery vehicle system
        pass
        
    def _calculate_rewards(self) -> Dict:
        """Calculate realistic rewards with variation"""
        
        # Current step metrics
        current_delay = sum(sum(i['queues'].values()) for i in self.intersections)
        current_throughput = sum(i['vehicles_served'] for i in self.intersections)
        
        # Normalize by time and traffic intensity
        delay_penalty = -current_delay * 2.0
        throughput_reward = current_throughput * 5.0
        fuel_penalty = -self.total_fuel * 0.1
        
        # Base penalty (makes rewards negative but variable)
        base_penalty = -50 - (self.traffic_intensity * 100)
        
        # Global reward with variation
        global_reward = base_penalty + delay_penalty + throughput_reward + fuel_penalty
        
        # Add noise for more realistic variation
        global_reward += random.gauss(0, 10)
        
        # Individual intersection rewards
        intersection_rewards = []
        for intersection in self.intersections:
            local_delay = sum(intersection['queues'].values())
            local_reward = global_reward - local_delay * 1.0
            intersection_rewards.append(local_reward)
            
        # Dispatcher reward
        dispatcher_reward = global_reward + current_throughput * 2.0
        
        return {
            'intersections': intersection_rewards,
            'dispatcher': dispatcher_reward,
            'global': global_reward
        }
        
    def _get_observations(self) -> Dict:
        """Get multi-agent observations"""
        # Intersection observations
        intersection_obs = []
        for intersection in self.intersections:
            obs = self._get_intersection_observation(intersection)
            intersection_obs.append(obs)
            
        # Dispatcher observation
        dispatcher_obs = self._get_dispatcher_observation()
        
        return {
            'intersections': np.array(intersection_obs, dtype=np.float32),
            'dispatcher': np.array(dispatcher_obs, dtype=np.float32)
        }
        
    def _get_intersection_observation(self, intersection) -> List[float]:
        """Get observation for intersection agent"""
        obs = []
        
        # Queue lengths (4 values)
        obs.extend([intersection['queues'][d] for d in ['north', 'south', 'east', 'west']])
        
        # Current phase one-hot (3 values)
        phase_encoding = [0, 0, 0]
        phase_idx = SIGNAL_PHASES.index(intersection['current_phase'])
        phase_encoding[phase_idx] = 1
        obs.extend(phase_encoding)
        
        # Phase timer (1 value)
        obs.append(intersection['phase_timer'] / 50.0)
        
        # Traffic intensity (1 value)
        obs.append(self.traffic_intensity)
        
        # Local performance (2 values)
        obs.append(intersection['total_delay'] / 1000.0)
        obs.append(intersection['vehicles_served'] / 100.0)
        
        # Pad to reach target dimension
        while len(obs) < INTERSECTION_OBS_DIM:
            obs.append(0.0)
            
        return obs[:INTERSECTION_OBS_DIM]
        
    def _get_dispatcher_observation(self) -> List[float]:
        """Get observation for dispatcher agent"""
        obs = []
        
        # Global traffic state (5 values)
        obs.append(len(self.vehicles) / self.max_vehicles)
        obs.append(self.traffic_intensity)
        obs.append(self.total_delay / 1000.0)
        obs.append(self.total_throughput / 100.0)
        obs.append(self.total_fuel / 100.0)
        
        # Intersection summary (4 values)
        total_queues = sum(sum(i['queues'].values()) for i in self.intersections)
        obs.append(total_queues / 60.0)  # Normalized
        
        avg_served = np.mean([i['vehicles_served'] for i in self.intersections])
        obs.append(avg_served / 50.0)
        
        # Time-based features (2 values)
        obs.append((self.current_step % 200) / 200.0)  # Cycle position
        obs.append(self.current_step / 1000.0)  # Episode progress
        
        # Pad to reach target dimension
        while len(obs) < DISPATCHER_OBS_DIM:
            obs.append(0.0)
            
        return obs[:DISPATCHER_OBS_DIM]
        
    def _get_info(self) -> Dict:
        """Get additional information"""
        return {
            'total_delay': self.total_delay,
            'total_throughput': self.total_throughput,
            'total_fuel': self.total_fuel,
            'traffic_intensity': self.traffic_intensity,
            'active_vehicles': len(self.vehicles),
            'avg_queue_length': np.mean([sum(i['queues'].values()) for i in self.intersections])
        }
        
    def get_metrics(self) -> Dict:
        """Get performance metrics"""
        return {
            'total_delay': self.total_delay,
            'throughput': self.total_throughput,
            'fuel_consumption': self.total_fuel,
            'late_deliveries': 0,  # Placeholder
            'total_stops': sum(sum(i['queues'].values()) for i in self.intersections)
        }
        
    def render(self, mode='human'):
        """Render environment state"""
        if mode == 'human':
            print(f"Step: {self.current_step}, Intensity: {self.traffic_intensity:.2f}")
            print(f"Vehicles: {len(self.vehicles)}, Throughput: {self.total_throughput}")
            print(f"Total delay: {self.total_delay}")
            
            for i, intersection in enumerate(self.intersections):
                queues = intersection['queues']
                phase = intersection['current_phase']
                print(f"  Int {i}: {phase}, Queues: N={queues['north']}, "
                      f"S={queues['south']}, E={queues['east']}, W={queues['west']}")
            print("-" * 50)