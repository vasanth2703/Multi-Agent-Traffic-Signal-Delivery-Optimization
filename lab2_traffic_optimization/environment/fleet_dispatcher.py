"""
Fleet dispatcher for coordinating delivery vehicle routes
"""

import numpy as np
from typing import List, Dict, Tuple, Any
import networkx as nx
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.environment_config import *


class FleetDispatcher:
    """
    Central fleet dispatcher that coordinates delivery routes using RL + OR-Tools
    """
    
    def __init__(self, road_network: nx.Graph):
        self.road_network = road_network
        self.solver_calls = 0
        self.route_templates = self._create_route_templates()
        
        # Performance tracking
        self.total_distance = 0
        self.on_time_deliveries = 0
        self.total_deliveries = 0
        
    def reset(self):
        """Reset dispatcher state"""
        self.solver_calls = 0
        self.total_distance = 0
        self.on_time_deliveries = 0
        self.total_deliveries = 0
        
    def step(self, action: int, orders: List[Dict]):
        """Execute dispatcher action"""
        if action == 0:
            # Call OR-Tools solver
            self._solve_with_ortools(orders)
        else:
            # Use route templates
            self._use_route_templates(orders)
            
    def _solve_with_ortools(self, orders: List[Dict]):
        """Solve vehicle routing problem using OR-Tools"""
        if not orders or self.solver_calls >= 10:  # Limit solver calls
            return
            
        self.solver_calls += 1
        
        # Prepare data for OR-Tools
        unassigned_orders = [o for o in orders if not o['assigned']]
        if not unassigned_orders:
            return
            
        # Create distance matrix
        locations = [(0, 0)]  # Depot
        for order in unassigned_orders:
            locations.append(order['pickup'])
            locations.append(order['delivery'])
            
        distance_matrix = self._create_distance_matrix(locations)
        
        # Create routing model
        manager = pywrapcp.RoutingIndexManager(
            len(locations), NUM_DELIVERY_VEHICLES, 0
        )
        routing = pywrapcp.RoutingModel(manager)
        
        # Define cost callback
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return distance_matrix[from_node][to_node]
            
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Add capacity constraints
        def demand_callback(from_index):
            from_node = manager.IndexToNode(from_index)
            if from_node == 0:  # Depot
                return 0
            # Pickup locations have positive demand, delivery locations negative
            order_idx = (from_node - 1) // 2
            if (from_node - 1) % 2 == 0:  # Pickup
                return 1
            else:  # Delivery
                return -1
                
        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(
            demand_callback_index,
            0,  # null capacity slack
            [MAX_DELIVERY_CAPACITY] * NUM_DELIVERY_VEHICLES,  # vehicle capacities
            True,  # start cumul to zero
            'Capacity'
        )
        
        # Add time window constraints
        def time_callback(from_index, to_index):
            return distance_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
            
        time_callback_index = routing.RegisterTransitCallback(time_callback)
        routing.AddDimension(
            time_callback_index,
            30,  # allow waiting time
            DELIVERY_TIME_WINDOW,  # maximum time per vehicle
            False,  # don't force start cumul to zero
            'Time'
        )
        
        # Set search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.time_limit.seconds = 1  # Quick solve
        
        # Solve
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            self._process_solution(manager, routing, solution, unassigned_orders)
            
    def _use_route_templates(self, orders: List[Dict]):
        """Use predefined route templates for quick assignment"""
        unassigned_orders = [o for o in orders if not o['assigned']]
        
        for i, order in enumerate(unassigned_orders[:NUM_DELIVERY_VEHICLES]):
            # Simple assignment to nearest available vehicle
            order['assigned'] = True
            order['assigned_vehicle'] = i % NUM_DELIVERY_VEHICLES
            
    def _create_distance_matrix(self, locations: List[Tuple[int, int]]) -> List[List[int]]:
        """Create distance matrix between locations"""
        n = len(locations)
        matrix = [[0] * n for _ in range(n)]
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    try:
                        path_length = nx.shortest_path_length(
                            self.road_network, locations[i], locations[j]
                        )
                        matrix[i][j] = path_length
                    except nx.NetworkXNoPath:
                        matrix[i][j] = 999  # Large penalty for unreachable
                        
        return matrix
        
    def _process_solution(self, manager, routing, solution, orders):
        """Process OR-Tools solution and assign routes"""
        for vehicle_id in range(NUM_DELIVERY_VEHICLES):
            index = routing.Start(vehicle_id)
            route_orders = []
            
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                if node > 0:  # Not depot
                    order_idx = (node - 1) // 2
                    if order_idx < len(orders):
                        route_orders.append(orders[order_idx])
                        orders[order_idx]['assigned'] = True
                        orders[order_idx]['assigned_vehicle'] = vehicle_id
                        
                index = solution.Value(routing.NextVar(index))
                
    def _create_route_templates(self) -> List[List[Tuple[int, int]]]:
        """Create predefined route templates for quick assignment"""
        templates = [
            # Template 1: Clockwise around grid
            [(0, 0), (0, 2), (2, 2), (2, 0), (0, 0)],
            # Template 2: Counter-clockwise
            [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)],
            # Template 3: Cross pattern
            [(0, 0), (1, 1), (2, 2), (1, 1), (0, 0)]
        ]
        return templates
        
    def get_observation(self, vehicles: List, orders: List[Dict], 
                       road_network: nx.Graph) -> List[float]:
        """Get observation for dispatcher agent"""
        obs = []
        
        # Vehicle states (position, capacity, next deadline slack)
        for i in range(NUM_DELIVERY_VEHICLES):
            if i < len(vehicles):
                vehicle = vehicles[i]
                obs.extend([
                    vehicle.position[0] / GRID_WIDTH,
                    vehicle.position[1] / GRID_HEIGHT,
                    vehicle.current_capacity / MAX_DELIVERY_CAPACITY,
                    vehicle.get_next_deadline_slack() / DELIVERY_TIME_WINDOW
                ])
            else:
                obs.extend([0, 0, 0, 0])
                
        # Order states (ready orders with time windows, locations)
        ready_orders = [o for o in orders if not o['assigned']][:5]  # Top 5
        for i in range(5):
            if i < len(ready_orders):
                order = ready_orders[i]
                obs.extend([
                    order['pickup'][0] / GRID_WIDTH,
                    order['pickup'][1] / GRID_HEIGHT,
                    order['delivery'][0] / GRID_WIDTH,
                    order['delivery'][1] / GRID_HEIGHT,
                    max(0, order['deadline'] - len(orders)) / DELIVERY_TIME_WINDOW
                ])
            else:
                obs.extend([0, 0, 0, 0, 0])
                
        # Network summary (mean, 95th percentile of link speeds/occupancies)
        link_occupancies = []
        for edge in road_network.edges():
            capacity = road_network.edges[edge]['capacity']
            current = road_network.edges[edge]['current_vehicles']
            occupancy = current / capacity if capacity > 0 else 0
            link_occupancies.append(occupancy)
            
        if link_occupancies:
            obs.append(np.mean(link_occupancies))
            obs.append(np.percentile(link_occupancies, 95))
        else:
            obs.extend([0, 0])
            
        # Performance metrics
        obs.append(self.solver_calls / 10.0)  # Normalized
        obs.append(self.on_time_deliveries / max(1, self.total_deliveries))
        
        # Pad to reach DISPATCHER_OBS_DIM (40)
        while len(obs) < DISPATCHER_OBS_DIM:
            obs.append(0.0)
            
        return obs[:DISPATCHER_OBS_DIM]
        
    def update_performance(self, delivery_completed: bool, on_time: bool, distance: float):
        """Update performance metrics"""
        if delivery_completed:
            self.total_deliveries += 1
            if on_time:
                self.on_time_deliveries += 1
                
        self.total_distance += distance
        
    def get_performance_metrics(self) -> Dict[str, float]:
        """Get dispatcher performance metrics"""
        return {
            'solver_calls': self.solver_calls,
            'total_distance': self.total_distance,
            'on_time_rate': self.on_time_deliveries / max(1, self.total_deliveries),
            'total_deliveries': self.total_deliveries
        }