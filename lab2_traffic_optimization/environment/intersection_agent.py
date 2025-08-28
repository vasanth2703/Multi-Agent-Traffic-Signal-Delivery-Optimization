"""
Intersection agent for traffic signal control
"""

import numpy as np
from typing import List, Tuple, Dict, Any
import networkx as nx

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.environment_config import *


class IntersectionAgent:
    """
    Individual intersection agent that controls traffic signals
    """
    
    def __init__(self, agent_id: int, position: Tuple[int, int], road_network: nx.Graph):
        self.agent_id = agent_id
        self.position = position
        self.road_network = road_network
        
        # Signal state
        self.current_phase = 'NS_GREEN'  # North-South green
        self.phase_timer = 0
        self.phase_duration = 10
        
        # Queue tracking for each incoming lane
        self.queues = {
            'north': 0,
            'south': 0, 
            'east': 0,
            'west': 0
        }
        
        # Performance metrics
        self.total_delay = 0
        self.vehicles_served = 0
        
    def reset(self):
        """Reset intersection state"""
        self.current_phase = 'NS_GREEN'
        self.phase_timer = 0
        self.phase_duration = 10
        self.queues = {direction: 0 for direction in self.queues}
        self.total_delay = 0
        self.vehicles_served = 0
        
    def step(self, action: int):
        """Execute action and update intersection state"""
        # Decode action: phase (0-2) and duration (0-3)
        phase_idx = action // len(PHASE_DURATIONS)
        duration_idx = action % len(PHASE_DURATIONS)
        
        new_phase = SIGNAL_PHASES[phase_idx]
        new_duration = PHASE_DURATIONS[duration_idx]
        
        # Update phase if timer expired or action changes phase
        if self.phase_timer >= self.phase_duration or new_phase != self.current_phase:
            self.current_phase = new_phase
            self.phase_duration = new_duration
            self.phase_timer = 0
        else:
            self.phase_timer += 1
            
        # Update queue lengths based on current phase
        self._update_queues()
        
    def _update_queues(self):
        """Update queue lengths based on signal phase"""
        # Vehicles can pass during green phases
        if self.current_phase == 'NS_GREEN':
            # North-South traffic can move
            self.queues['north'] = max(0, self.queues['north'] - 2)
            self.queues['south'] = max(0, self.queues['south'] - 2)
            self.vehicles_served += min(2, self.queues['north'] + self.queues['south'])
            
        elif self.current_phase == 'EW_GREEN':
            # East-West traffic can move
            self.queues['east'] = max(0, self.queues['east'] - 2)
            self.queues['west'] = max(0, self.queues['west'] - 2)
            self.vehicles_served += min(2, self.queues['east'] + self.queues['west'])
            
        # All vehicles wait during ALL_RED phase
        if self.current_phase == 'ALL_RED':
            for direction in self.queues:
                self.total_delay += self.queues[direction]
                
    def can_vehicle_pass(self, current_pos: Tuple[int, int], next_pos: Tuple[int, int]) -> bool:
        """Check if vehicle can pass through intersection"""
        if current_pos != self.position:
            return True  # Not at this intersection
            
        # Determine movement direction
        dx = next_pos[0] - current_pos[0]
        dy = next_pos[1] - current_pos[1]
        
        # Check if movement is allowed based on current phase
        if self.current_phase == 'NS_GREEN':
            return dy != 0  # North-South movement allowed
        elif self.current_phase == 'EW_GREEN':
            return dx != 0  # East-West movement allowed
        else:  # ALL_RED
            return False
            
    def add_vehicle_to_queue(self, direction: str):
        """Add vehicle to queue from specified direction"""
        if direction in self.queues:
            self.queues[direction] = min(self.queues[direction] + 1, MAX_QUEUE_LENGTH)
            
    def get_observation(self, vehicles: List[Dict]) -> np.ndarray:
        """Get observation for this intersection agent"""
        obs = []
        
        # Queue lengths (4 values)
        obs.extend([self.queues[direction] for direction in ['north', 'south', 'east', 'west']])
        
        # Current phase one-hot encoding (3 values)
        phase_encoding = [0, 0, 0]
        phase_idx = SIGNAL_PHASES.index(self.current_phase)
        phase_encoding[phase_idx] = 1
        obs.extend(phase_encoding)
        
        # Phase elapsed time (1 value)
        obs.append(self.phase_timer / MAX_PHASE_DURATION)
        
        # Short-horizon arrival estimates (4 values)
        arrival_estimates = self._estimate_arrivals(vehicles)
        obs.extend(arrival_estimates)
        
        # Neighbor spillback flags (4 values)
        neighbor_spillback = self._get_neighbor_spillback()
        obs.extend(neighbor_spillback)
        
        # Additional features to reach target dimension
        # Average queue length, total vehicles served, etc.
        obs.append(np.mean(list(self.queues.values())) / MAX_QUEUE_LENGTH)
        obs.append(self.vehicles_served / 100.0)  # Normalized
        obs.append(self.total_delay / 1000.0)     # Normalized
        
        # Pad to reach INTERSECTION_OBS_DIM (25)
        while len(obs) < INTERSECTION_OBS_DIM:
            obs.append(0.0)
            
        return np.array(obs[:INTERSECTION_OBS_DIM], dtype=np.float32)
        
    def _estimate_arrivals(self, vehicles: List[Dict]) -> List[float]:
        """Estimate vehicle arrivals in next H steps"""
        estimates = [0, 0, 0, 0]  # north, south, east, west
        
        for vehicle in vehicles:
            if len(vehicle['path']) > 1:
                # Check if vehicle is approaching this intersection
                for i in range(min(3, len(vehicle['path']) - 1)):
                    if vehicle['path'][i] == self.position:
                        # Determine approach direction
                        prev_pos = vehicle['path'][i-1] if i > 0 else vehicle['position']
                        dx = self.position[0] - prev_pos[0]
                        dy = self.position[1] - prev_pos[1]
                        
                        if dx > 0:
                            estimates[3] += 1  # Coming from west
                        elif dx < 0:
                            estimates[2] += 1  # Coming from east
                        elif dy > 0:
                            estimates[0] += 1  # Coming from north
                        elif dy < 0:
                            estimates[1] += 1  # Coming from south
                        break
                        
        return [min(e / 5.0, 1.0) for e in estimates]  # Normalized
        
    def _get_neighbor_spillback(self) -> List[float]:
        """Get spillback information from neighboring intersections"""
        # Simplified - in practice would communicate with neighbors
        return [0.0, 0.0, 0.0, 0.0]
        
    def get_local_delay(self) -> float:
        """Get local delay metric for reward calculation"""
        return sum(self.queues.values())
        
    def get_performance_metrics(self) -> Dict[str, float]:
        """Get performance metrics for this intersection"""
        return {
            'total_delay': self.total_delay,
            'vehicles_served': self.vehicles_served,
            'average_queue_length': np.mean(list(self.queues.values())),
            'max_queue_length': max(self.queues.values()),
            'current_phase': self.current_phase,
            'phase_timer': self.phase_timer
        }