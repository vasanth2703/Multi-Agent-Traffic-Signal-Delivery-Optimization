"""
Visualization utilities for traffic optimization
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, List, Any
import networkx as nx


class TrafficVisualizer:
    """
    Visualization utilities for traffic environment and performance metrics
    """
    
    def __init__(self):
        self.fig = None
        self.axes = None
        plt.ion()  # Interactive mode
        
    def render(self, env):
        """Render current environment state"""
        if self.fig is None:
            self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 10))
            self.fig.suptitle('Multi-Agent Traffic Optimization')
            
        # Clear previous plots
        for ax in self.axes.flat:
            ax.clear()
            
        # Plot 1: Traffic grid with vehicles and intersections
        self._plot_traffic_grid(env, self.axes[0, 0])
        
        # Plot 2: Queue lengths at intersections
        self._plot_queue_lengths(env, self.axes[0, 1])
        
        # Plot 3: Delivery vehicle status
        self._plot_delivery_status(env, self.axes[1, 0])
        
        # Plot 4: Performance metrics
        self._plot_performance_metrics(env, self.axes[1, 1])
        
        plt.tight_layout()
        plt.pause(0.1)
        
    def _plot_traffic_grid(self, env, ax):
        """Plot traffic grid with vehicles and intersections"""
        ax.set_title('Traffic Grid')
        ax.set_xlim(-0.5, env.grid_width - 0.5)
        ax.set_ylim(-0.5, env.grid_height - 0.5)
        ax.set_aspect('equal')
        
        # Draw road network
        pos = {node: node for node in env.road_network.nodes()}
        nx.draw_networkx_edges(env.road_network, pos, ax=ax, alpha=0.3)
        
        # Draw intersections
        for intersection in env.intersections:
            x, y = intersection.position
            color = 'red' if intersection.current_phase == 'ALL_RED' else 'green'
            ax.scatter(x, y, c=color, s=200, marker='s', alpha=0.7)
            ax.text(x, y, f'I{intersection.agent_id}', ha='center', va='center')
            
        # Draw regular vehicles
        for vehicle in env.vehicles:
            x, y = vehicle['position']
            ax.scatter(x, y, c='blue', s=50, marker='o', alpha=0.8)
            
        # Draw delivery vehicles
        for vehicle in env.delivery_vehicles:
            x, y = vehicle.position
            color = 'orange' if vehicle.is_moving else 'purple'
            ax.scatter(x, y, c=color, s=100, marker='^', alpha=0.8)
            ax.text(x, y+0.2, f'D{vehicle.vehicle_id}', ha='center', va='bottom', fontsize=8)
            
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        
    def _plot_queue_lengths(self, env, ax):
        """Plot queue lengths at intersections"""
        ax.set_title('Intersection Queue Lengths')
        
        intersection_ids = [f'I{i.agent_id}' for i in env.intersections]
        directions = ['North', 'South', 'East', 'West']
        
        queue_data = []
        for intersection in env.intersections:
            queue_data.append([
                intersection.queues['north'],
                intersection.queues['south'],
                intersection.queues['east'],
                intersection.queues['west']
            ])
            
        queue_data = np.array(queue_data)
        
        # Create stacked bar chart
        bottom = np.zeros(len(intersection_ids))
        colors = ['red', 'blue', 'green', 'orange']
        
        for i, direction in enumerate(directions):
            ax.bar(intersection_ids, queue_data[:, i], bottom=bottom, 
                  label=direction, color=colors[i], alpha=0.7)
            bottom += queue_data[:, i]
            
        ax.set_ylabel('Queue Length')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    def _plot_delivery_status(self, env, ax):
        """Plot delivery vehicle status"""
        ax.set_title('Delivery Vehicle Status')
        
        vehicle_ids = [f'D{v.vehicle_id}' for v in env.delivery_vehicles]
        capacities = [v.current_capacity for v in env.delivery_vehicles]
        max_capacities = [v.max_capacity for v in env.delivery_vehicles]
        
        # Bar chart of current vs max capacity
        x_pos = np.arange(len(vehicle_ids))
        ax.bar(x_pos, max_capacities, alpha=0.3, label='Max Capacity', color='gray')
        ax.bar(x_pos, capacities, alpha=0.8, label='Current Load', color='orange')
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels(vehicle_ids)
        ax.set_ylabel('Capacity')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add status text
        for i, vehicle in enumerate(env.delivery_vehicles):
            status = 'Moving' if vehicle.is_moving else 'Idle'
            ax.text(i, capacities[i] + 0.1, status, ha='center', va='bottom', fontsize=8)
            
    def _plot_performance_metrics(self, env, ax):
        """Plot current performance metrics"""
        ax.set_title('Performance Metrics')
        
        metrics = env.get_metrics()
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        # Normalize values for better visualization
        normalized_values = []
        for name, value in zip(metric_names, metric_values):
            if name == 'total_delay':
                normalized_values.append(min(value / 100, 10))  # Cap at 10
            elif name == 'throughput':
                normalized_values.append(value)
            elif name == 'late_deliveries':
                normalized_values.append(value)
            elif name == 'fuel_consumption':
                normalized_values.append(min(value / 50, 10))  # Cap at 10
            else:
                normalized_values.append(value)
                
        colors = ['red', 'green', 'blue', 'orange', 'purple'][:len(metric_names)]
        bars = ax.bar(metric_names, normalized_values, color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                   f'{value:.1f}', ha='center', va='bottom', fontsize=8)
                   
        ax.set_ylabel('Normalized Value')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
    def plot_training_curves(self, metrics_history: Dict[str, List[float]], 
                           save_path: str = None):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Progress')
        
        # Plot 1: Rewards
        if 'rewards' in metrics_history:
            axes[0, 0].plot(metrics_history['rewards'])
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True, alpha=0.3)
            
        # Plot 2: Total Delay
        if 'total_delay' in metrics_history:
            axes[0, 1].plot(metrics_history['total_delay'])
            axes[0, 1].set_title('Total Delay')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Delay (steps)')
            axes[0, 1].grid(True, alpha=0.3)
            
        # Plot 3: Throughput
        if 'throughput' in metrics_history:
            axes[1, 0].plot(metrics_history['throughput'])
            axes[1, 0].set_title('Vehicle Throughput')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Vehicles Served')
            axes[1, 0].grid(True, alpha=0.3)
            
        # Plot 4: Late Deliveries
        if 'late_deliveries' in metrics_history:
            axes[1, 1].plot(metrics_history['late_deliveries'])
            axes[1, 1].set_title('Late Deliveries')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].grid(True, alpha=0.3)
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
        
    def plot_heatmap(self, data: np.ndarray, labels: List[str], 
                    title: str, save_path: str = None):
        """Plot heatmap for correlation analysis"""
        plt.figure(figsize=(10, 8))
        
        sns.heatmap(data, annot=True, cmap='coolwarm', center=0,
                   xticklabels=labels, yticklabels=labels)
        
        plt.title(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
        
    def close(self):
        """Close visualization"""
        if self.fig:
            plt.close(self.fig)
            self.fig = None
            self.axes = None