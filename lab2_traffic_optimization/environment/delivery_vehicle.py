"""
Delivery vehicle implementation for the fleet
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import networkx as nx

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.environment_config import *


class DeliveryVehicle:
    """
    Individual delivery vehicle with route execution and performance tracking
    """
    
    def __init__(self, vehicle_id: int, capacity: int, start_position: Tuple[int, int]):
        self.vehicle_id = vehicle_id
        self.max_capacity = capacity
        self.current_capacity = 0
        self.position = start_position
        self.start_position = start_position
        
        # Route and order management
        self.current_route = []
        self.assigned_orders = []
        self.completed_orders = []
        
        # Performance tracking
        self.total_distance = 0
        self.fuel_consumption = 0
        self.late_deliveries = 0
        self.on_time_deliveries = 0
        
        # State tracking
        self.is_moving = False
        self.current_target = None
        self.steps_to_target = 0
        
    def reset(self):
        """Reset vehicle to initial state"""
        self.current_capacity = 0
        self.position = self.start_position
        self.current_route = []
        self.assigned_orders = []
        self.completed_orders = []
        
        self.total_distance = 0
        self.fuel_consumption = 0
        self.late_deliveries = 0
        self.on_time_deliveries = 0
        
        self.is_moving = False
        self.current_target = None
        self.steps_to_target = 0
        
    def assign_order(self, order: Dict):
        """Assign a new order to this vehicle"""
        if self.current_capacity < self.max_capacity:
            self.assigned_orders.append(order)
            order['assigned_vehicle'] = self.vehicle_id
            return True
        return False
        
    def update(self, current_step: int):
        """Update vehicle state for current step"""
        if not self.current_route and self.assigned_orders:
            self._plan_route()
            
        if self.current_route:
            self._execute_route_step()
            
        # Update fuel consumption
        if self.is_moving:
            self.fuel_consumption += 1.0
        else:
            self.fuel_consumption += 0.1  # Idling
            
        # Check for completed deliveries
        self._check_completed_deliveries(current_step)
        
    def _plan_route(self):
        """Plan route for assigned orders"""
        if not self.assigned_orders:
            return
            
        # Simple greedy route planning
        # In practice, this would use more sophisticated algorithms
        route_points = [self.position]
        
        # Add pickup and delivery points
        for order in self.assigned_orders:
            route_points.append(order['pickup'])
            route_points.append(order['delivery'])
            
        # Create simple route (can be optimized)
        self.current_route = route_points[1:]  # Exclude current position
        self.current_target = self.current_route[0] if self.current_route else None
        
        if self.current_target:
            self.steps_to_target = self._calculate_distance(self.position, self.current_target)
            self.is_moving = True
            
    def _execute_route_step(self):
        """Execute one step of the current route"""
        if not self.current_target:
            return
            
        if self.steps_to_target > 0:
            self.steps_to_target -= 1
            self.total_distance += 1
            
        if self.steps_to_target == 0:
            # Reached target
            self.position = self.current_target
            self._handle_arrival()
            
            # Move to next target
            if self.current_route:
                self.current_route = self.current_route[1:]
                if self.current_route:
                    self.current_target = self.current_route[0]
                    self.steps_to_target = self._calculate_distance(
                        self.position, self.current_target
                    )
                else:
                    self.current_target = None
                    self.is_moving = False
            else:
                self.current_target = None
                self.is_moving = False
                
    def _handle_arrival(self):
        """Handle arrival at a location (pickup or delivery)"""
        # Check if this is a pickup or delivery location
        for order in self.assigned_orders[:]:
            if order['pickup'] == self.position and not order.get('picked_up', False):
                # Pickup
                order['picked_up'] = True
                self.current_capacity += 1
                
            elif order['delivery'] == self.position and order.get('picked_up', False):
                # Delivery
                order['delivered'] = True
                self.current_capacity -= 1
                self.assigned_orders.remove(order)
                self.completed_orders.append(order)
                
    def _check_completed_deliveries(self, current_step: int):
        """Check for late deliveries and update metrics"""
        for order in self.completed_orders:
            if not order.get('metrics_updated', False):
                if current_step <= order['deadline']:
                    self.on_time_deliveries += 1
                else:
                    self.late_deliveries += 1
                order['metrics_updated'] = True
                
    def _calculate_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
        
    def has_late_delivery(self) -> bool:
        """Check if vehicle has any late deliveries"""
        return self.late_deliveries > 0
        
    def get_fuel_consumption(self) -> float:
        """Get current fuel consumption"""
        return self.fuel_consumption
        
    def get_next_deadline_slack(self) -> float:
        """Get slack time for next delivery deadline"""
        if not self.assigned_orders:
            return DELIVERY_TIME_WINDOW
            
        next_deadline = min(order['deadline'] for order in self.assigned_orders)
        current_time = len(self.completed_orders)  # Approximation
        
        return max(0, next_deadline - current_time)
        
    def get_current_load(self) -> float:
        """Get current load as percentage of capacity"""
        return self.current_capacity / self.max_capacity
        
    def is_available(self) -> bool:
        """Check if vehicle is available for new orders"""
        return self.current_capacity < self.max_capacity and len(self.assigned_orders) < 3
        
    def get_performance_metrics(self) -> Dict[str, float]:
        """Get vehicle performance metrics"""
        total_deliveries = self.on_time_deliveries + self.late_deliveries
        
        return {
            'total_distance': self.total_distance,
            'fuel_consumption': self.fuel_consumption,
            'on_time_deliveries': self.on_time_deliveries,
            'late_deliveries': self.late_deliveries,
            'on_time_rate': self.on_time_deliveries / max(1, total_deliveries),
            'current_capacity': self.current_capacity,
            'utilization': self.current_capacity / self.max_capacity,
            'orders_completed': len(self.completed_orders),
            'orders_assigned': len(self.assigned_orders)
        }
        
    def get_state_info(self) -> Dict:
        """Get current state information"""
        return {
            'vehicle_id': self.vehicle_id,
            'position': self.position,
            'current_capacity': self.current_capacity,
            'max_capacity': self.max_capacity,
            'is_moving': self.is_moving,
            'current_target': self.current_target,
            'steps_to_target': self.steps_to_target,
            'assigned_orders': len(self.assigned_orders),
            'route_length': len(self.current_route)
        }