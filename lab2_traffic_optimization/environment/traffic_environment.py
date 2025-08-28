"""
Main traffic environment implementing multi-agent RL for traffic optimization
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Any
import networkx as nx

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.environment_config import *
from environment.intersection_agent import IntersectionAgent
from environment.fleet_dispatcher import FleetDispatcher
from environment.delivery_vehicle import DeliveryVehicle


class TrafficEnvironment(gym.Env):
    """
    Multi-agent traffic environment with intersections and delivery vehicles
    """
    
    def __init__(self, config: Dict = None):
        super().__init__()
        
        self.config = config or {}
        self.grid_width = GRID_WIDTH
        self.grid_height = GRID_HEIGHT
        
        # Initialize road network
        self._create_road_network()
        
        # Initialize agents
        self.intersections = self._create_intersections()
        self.fleet_dispatcher = FleetDispatcher(self.road_network)
        self.delivery_vehicles = self._create_delivery_vehicles()
        
        # Environment state
        self.current_step = 0
        self.vehicles = []  # Regular traffic vehicles
        self.orders = []    # Delivery orders
        
        # Metrics tracking
        self.metrics = {
            'total_delay': 0,
            'total_stops': 0,
            'late_deliveries': 0,
            'fuel_consumption': 0,
            'throughput': 0
        }
        
        # Define action and observation spaces
        self._setup_spaces()
        
    def _create_road_network(self):
        """Create road network graph"""
        self.road_network = nx.grid_2d_graph(self.grid_width, self.grid_height)
        
        # Add edge attributes (capacity, speed limit, etc.)
        for edge in self.road_network.edges():
            self.road_network.edges[edge]['capacity'] = MAX_VEHICLES_PER_LANE
            self.road_network.edges[edge]['current_vehicles'] = 0
            self.road_network.edges[edge]['speed_limit'] = VEHICLE_SPEED
            
    def _create_intersections(self) -> List[IntersectionAgent]:
        """Create intersection agents at key nodes"""
        intersections = []
        
        # Place intersections at strategic locations
        intersection_positions = [
            (1, 1), (1, 3), (3, 1), (3, 3)
        ]
        
        for i, pos in enumerate(intersection_positions):
            intersection = IntersectionAgent(
                agent_id=i,
                position=pos,
                road_network=self.road_network
            )
            intersections.append(intersection)
            
        return intersections
        
    def _create_delivery_vehicles(self) -> List[DeliveryVehicle]:
        """Create delivery vehicles"""
        vehicles = []
        
        for i in range(NUM_DELIVERY_VEHICLES):
            vehicle = DeliveryVehicle(
                vehicle_id=i,
                capacity=MAX_DELIVERY_CAPACITY,
                start_position=(0, 0)
            )
            vehicles.append(vehicle)
            
        return vehicles
        
    def _setup_spaces(self):
        """Setup action and observation spaces"""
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
            'intersections': spaces.MultiDiscrete([
                INTERSECTION_ACTION_SPACE for _ in self.intersections
            ]),
            'dispatcher': spaces.Discrete(DISPATCHER_ACTION_SPACE)
        })
        
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.vehicles = []
        self.orders = []
        
        # Reset all agents
        for intersection in self.intersections:
            intersection.reset()
            
        self.fleet_dispatcher.reset()
        
        for vehicle in self.delivery_vehicles:
            vehicle.reset()
            
        # Reset metrics
        self.metrics = {key: 0 for key in self.metrics}
        
        # Reset road network state
        for edge in self.road_network.edges():
            self.road_network.edges[edge]['current_vehicles'] = 0
            
        return self._get_observations(), {}
        
    def step(self, actions: Dict):
        """Execute one environment step"""
        self.current_step += 1
        
        # Execute intersection actions
        intersection_actions = actions['intersections']
        for i, action in enumerate(intersection_actions):
            self.intersections[i].step(action)
            
        # Execute dispatcher action (every K steps)
        if self.current_step % 10 == 0:  # Hierarchical timing
            dispatcher_action = actions['dispatcher']
            self.fleet_dispatcher.step(dispatcher_action, self.orders)
            
        # Simulate traffic flow
        self._simulate_traffic()
        
        # Generate new orders
        self._generate_orders()
        
        # Update delivery vehicles
        self._update_delivery_vehicles()
        
        # Calculate rewards
        rewards = self._calculate_rewards()
        
        # Check if episode is done
        done = self.current_step >= 1000  # Episode length
        
        # Update metrics
        self._update_metrics()
        
        return self._get_observations(), rewards, done, done, {}
        
    def _simulate_traffic(self):
        """Simulate regular traffic flow"""
        # Spawn new vehicles
        if np.random.random() < VEHICLE_SPAWN_RATE:
            self._spawn_vehicle()
            
        # Move existing vehicles
        for vehicle in self.vehicles[:]:
            self._move_vehicle(vehicle)
            
    def _spawn_vehicle(self):
        """Spawn a new vehicle at random entry point"""
        entry_points = [(0, 0), (0, self.grid_height-1), 
                       (self.grid_width-1, 0), (self.grid_width-1, self.grid_height-1)]
        
        start = np.random.choice(len(entry_points))
        destination = np.random.choice(len(entry_points))
        
        if start != destination:
            vehicle = {
                'id': len(self.vehicles),
                'position': entry_points[start],
                'destination': entry_points[destination],
                'path': [],
                'wait_time': 0
            }
            self.vehicles.append(vehicle)
            
    def _move_vehicle(self, vehicle):
        """Move vehicle along its path"""
        # Simple movement logic - can be enhanced
        if not vehicle['path']:
            # Calculate path to destination
            try:
                vehicle['path'] = nx.shortest_path(
                    self.road_network, 
                    vehicle['position'], 
                    vehicle['destination']
                )
            except nx.NetworkXNoPath:
                self.vehicles.remove(vehicle)
                return
                
        # Check if can move (intersection control)
        current_pos = vehicle['position']
        if len(vehicle['path']) > 1:
            next_pos = vehicle['path'][1]
            
            # Check intersection control
            can_move = True
            for intersection in self.intersections:
                if intersection.position == current_pos:
                    can_move = intersection.can_vehicle_pass(current_pos, next_pos)
                    break
                    
            if can_move:
                vehicle['position'] = next_pos
                vehicle['path'] = vehicle['path'][1:]
                
                # Remove if reached destination
                if vehicle['position'] == vehicle['destination']:
                    self.vehicles.remove(vehicle)
                    self.metrics['throughput'] += 1
            else:
                vehicle['wait_time'] += 1
                self.metrics['total_delay'] += 1
                
    def _generate_orders(self):
        """Generate new delivery orders"""
        if np.random.random() < 0.1:  # 10% chance per step
            order = {
                'id': len(self.orders),
                'pickup': (np.random.randint(0, self.grid_width),
                          np.random.randint(0, self.grid_height)),
                'delivery': (np.random.randint(0, self.grid_width),
                            np.random.randint(0, self.grid_height)),
                'deadline': self.current_step + DELIVERY_TIME_WINDOW,
                'assigned': False
            }
            self.orders.append(order)
            
    def _update_delivery_vehicles(self):
        """Update delivery vehicle states"""
        for vehicle in self.delivery_vehicles:
            vehicle.update(self.current_step)
            
    def _calculate_rewards(self) -> Dict:
        """Calculate multi-agent rewards"""
        # Global shared reward
        total_delay = sum(v['wait_time'] for v in self.vehicles)
        late_deliveries = sum(1 for v in self.delivery_vehicles 
                             if v.has_late_delivery())
        
        global_reward = (
            REWARD_WEIGHTS['total_delay'] * total_delay +
            REWARD_WEIGHTS['late_deliveries'] * late_deliveries +
            REWARD_WEIGHTS['fuel_co2'] * self._calculate_fuel_consumption()
        )
        
        # Individual intersection rewards
        intersection_rewards = []
        for intersection in self.intersections:
            local_delay = intersection.get_local_delay()
            local_reward = global_reward - 0.1 * local_delay
            intersection_rewards.append(local_reward)
            
        # Dispatcher reward
        dispatcher_reward = global_reward + 0.5 * self.metrics['throughput']
        
        return {
            'intersections': intersection_rewards,
            'dispatcher': dispatcher_reward,
            'global': global_reward
        }
        
    def _calculate_fuel_consumption(self) -> float:
        """Calculate total fuel consumption"""
        # Simplified fuel model
        fuel = 0
        for vehicle in self.vehicles:
            fuel += vehicle['wait_time'] * 0.1  # Idling consumption
            
        for vehicle in self.delivery_vehicles:
            fuel += vehicle.get_fuel_consumption()
            
        return fuel
        
    def _update_metrics(self):
        """Update performance metrics"""
        self.metrics['total_delay'] = sum(v['wait_time'] for v in self.vehicles)
        self.metrics['total_stops'] = sum(1 for v in self.vehicles if v['wait_time'] > 0)
        self.metrics['late_deliveries'] = sum(1 for v in self.delivery_vehicles 
                                            if v.has_late_delivery())
        self.metrics['fuel_consumption'] = self._calculate_fuel_consumption()
        
    def _get_observations(self) -> Dict:
        """Get multi-agent observations"""
        # Intersection observations
        intersection_obs = []
        for intersection in self.intersections:
            obs = intersection.get_observation(self.vehicles)
            intersection_obs.append(obs)
            
        # Dispatcher observation
        dispatcher_obs = self.fleet_dispatcher.get_observation(
            self.delivery_vehicles, self.orders, self.road_network
        )
        
        return {
            'intersections': np.array(intersection_obs, dtype=np.float32),
            'dispatcher': np.array(dispatcher_obs, dtype=np.float32)
        }
        
    def render(self, mode='human'):
        """Render the environment"""
        # Simple text-based rendering
        if mode == 'human':
            print(f"Step: {self.current_step}")
            print(f"Vehicles: {len(self.vehicles)}")
            print(f"Orders: {len(self.orders)}")
            print(f"Metrics: {self.metrics}")
            print("-" * 50)
            
    def get_metrics(self) -> Dict:
        """Get current performance metrics"""
        return self.metrics.copy()