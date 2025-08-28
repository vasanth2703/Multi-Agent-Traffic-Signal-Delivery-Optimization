"""
OR-Tools integration for vehicle routing optimization
"""

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np
from typing import List, Dict, Tuple, Optional


class ORToolsSolver:
    """
    OR-Tools Vehicle Routing Problem solver for delivery optimization
    """
    
    def __init__(self, num_vehicles: int = 3, depot: Tuple[int, int] = (0, 0)):
        self.num_vehicles = num_vehicles
        self.depot = depot
        self.distance_matrix = None
        self.locations = []
        
    def solve_vrp(self, orders: List[Dict], vehicle_capacities: List[int],
                  time_windows: List[Tuple[int, int]] = None,
                  max_solve_time: int = 30) -> Optional[Dict]:
        """
        Solve Vehicle Routing Problem with time windows and capacity constraints
        
        Args:
            orders: List of delivery orders with pickup/delivery locations
            vehicle_capacities: Capacity for each vehicle
            time_windows: Optional time windows for each location
            max_solve_time: Maximum solving time in seconds
            
        Returns:
            Solution dictionary with routes and metrics
        """
        
        if not orders:
            return None
            
        # Prepare locations (depot + pickup/delivery points)
        self.locations = [self.depot]
        order_mapping = {}
        
        for i, order in enumerate(orders):
            pickup_idx = len(self.locations)
            delivery_idx = pickup_idx + 1
            
            self.locations.append(order['pickup'])
            self.locations.append(order['delivery'])
            
            order_mapping[i] = {
                'pickup_idx': pickup_idx,
                'delivery_idx': delivery_idx
            }
        
        # Create distance matrix
        self._create_distance_matrix()
        
        # Create routing model
        manager = pywrapcp.RoutingIndexManager(
            len(self.locations), self.num_vehicles, 0
        )
        routing = pywrapcp.RoutingModel(manager)
        
        # Add distance constraint
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return self.distance_matrix[from_node][to_node]
        
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Add capacity constraints
        def demand_callback(from_index):
            from_node = manager.IndexToNode(from_index)
            if from_node == 0:  # Depot
                return 0
            
            # Check if this is a pickup or delivery location
            for order_idx, mapping in order_mapping.items():
                if from_node == mapping['pickup_idx']:
                    return 1  # Pickup increases load
                elif from_node == mapping['delivery_idx']:
                    return -1  # Delivery decreases load
            return 0
        
        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(
            demand_callback_index,
            0,  # null capacity slack
            vehicle_capacities,  # vehicle maximum capacities
            True,  # start cumul to zero
            'Capacity'
        )
        
        # Add pickup and delivery constraints
        for order_idx, mapping in order_mapping.items():
            pickup_index = manager.NodeToIndex(mapping['pickup_idx'])
            delivery_index = manager.NodeToIndex(mapping['delivery_idx'])
            routing.AddPickupAndDelivery(pickup_index, delivery_index)
            
            # Ensure same vehicle handles pickup and delivery
            routing.solver().Add(
                routing.VehicleVar(pickup_index) == routing.VehicleVar(delivery_index)
            )
            
            # Ensure pickup happens before delivery
            routing.solver().Add(
                routing.CumulVar(pickup_index, 'Capacity') <= 
                routing.CumulVar(delivery_index, 'Capacity')
            )
        
        # Add time window constraints if provided
        if time_windows:
            def time_callback(from_index, to_index):
                return self.distance_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
            
            time_callback_index = routing.RegisterTransitCallback(time_callback)
            routing.AddDimension(
                time_callback_index,
                30,  # allow waiting time
                300,  # maximum time per vehicle
                False,  # don't force start cumul to zero
                'Time'
            )
            
            time_dimension = routing.GetDimensionOrDie('Time')
            
            # Add time window constraints for each location
            for location_idx, (start_time, end_time) in enumerate(time_windows):
                if location_idx < len(self.locations):
                    index = manager.NodeToIndex(location_idx)
                    time_dimension.CumulVar(index).SetRange(start_time, end_time)
        
        # Set search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_parameters.time_limit.seconds = max_solve_time
        
        # Solve the problem
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            return self._extract_solution(manager, routing, solution, order_mapping)
        else:
            return None
    
    def _create_distance_matrix(self):
        """Create distance matrix between all locations"""
        n = len(self.locations)
        self.distance_matrix = [[0] * n for _ in range(n)]
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    # Manhattan distance
                    dist = abs(self.locations[i][0] - self.locations[j][0]) + \
                           abs(self.locations[i][1] - self.locations[j][1])
                    self.distance_matrix[i][j] = dist
    
    def _extract_solution(self, manager, routing, solution, order_mapping) -> Dict:
        """Extract solution from OR-Tools solver"""
        
        routes = {}
        total_distance = 0
        total_load = 0
        
        for vehicle_id in range(self.num_vehicles):
            route = []
            route_distance = 0
            route_load = 0
            
            index = routing.Start(vehicle_id)
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                route.append(self.locations[node_index])
                
                # Calculate load for this node
                if node_index > 0:  # Not depot
                    for order_idx, mapping in order_mapping.items():
                        if node_index == mapping['pickup_idx']:
                            route_load += 1
                        elif node_index == mapping['delivery_idx']:
                            route_load -= 1
                
                # Move to next node
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                
                if not routing.IsEnd(index):
                    route_distance += routing.GetArcCostForVehicle(
                        previous_index, index, vehicle_id
                    )
            
            routes[vehicle_id] = {
                'route': route,
                'distance': route_distance,
                'max_load': route_load
            }
            
            total_distance += route_distance
            total_load += route_load
        
        return {
            'routes': routes,
            'total_distance': total_distance,
            'total_load': total_load,
            'objective_value': solution.ObjectiveValue(),
            'status': 'OPTIMAL' if solution.status == routing.status.ROUTING_SUCCESS else 'FEASIBLE'
        }
    
    def solve_tsp(self, locations: List[Tuple[int, int]], 
                  start_location: Tuple[int, int] = None) -> Optional[List[Tuple[int, int]]]:
        """
        Solve Traveling Salesman Problem for a single vehicle
        
        Args:
            locations: List of locations to visit
            start_location: Starting location (default: depot)
            
        Returns:
            Optimal route as list of locations
        """
        
        if not locations:
            return []
        
        if start_location is None:
            start_location = self.depot
        
        # Prepare locations
        all_locations = [start_location] + locations
        self.locations = all_locations
        self._create_distance_matrix()
        
        # Create routing model for single vehicle
        manager = pywrapcp.RoutingIndexManager(len(all_locations), 1, 0)
        routing = pywrapcp.RoutingModel(manager)
        
        # Add distance constraint
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return self.distance_matrix[from_node][to_node]
        
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Set search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_parameters.time_limit.seconds = 10
        
        # Solve
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            route = []
            index = routing.Start(0)
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                route.append(all_locations[node_index])
                index = solution.Value(routing.NextVar(index))
            
            return route
        
        return None
    
    def calculate_route_metrics(self, route: List[Tuple[int, int]]) -> Dict[str, float]:
        """Calculate metrics for a given route"""
        
        if len(route) < 2:
            return {'distance': 0, 'duration': 0}
        
        total_distance = 0
        for i in range(len(route) - 1):
            dist = abs(route[i][0] - route[i+1][0]) + abs(route[i][1] - route[i+1][1])
            total_distance += dist
        
        # Assume 1 time unit per distance unit
        duration = total_distance
        
        return {
            'distance': total_distance,
            'duration': duration,
            'num_stops': len(route) - 1
        }