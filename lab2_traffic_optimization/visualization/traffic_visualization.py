#!/usr/bin/env python
"""
Traffic Optimization Visualization

This module provides visualization for the traffic optimization environment
using Pygame to render the traffic grid, vehicles, and traffic signals.
"""

import os
import sys
import time
import numpy as np
import pygame
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.realistic_traffic_environment import RealisticTrafficEnvironment
from environment.intersection_agent import IntersectionAgent
from environment.delivery_vehicle import DeliveryVehicle


# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
YELLOW = (255, 255, 0)
BLUE = (0, 0, 255)
GRAY = (200, 200, 200)
DARK_GRAY = (100, 100, 100)


class TrafficVisualization:
    """Visualization for traffic optimization environment"""

    def __init__(self, env, width=1200, height=800):
        """Initialize visualization
        
        Args:
            env: Traffic environment instance
            width: Screen width
            height: Screen height
        """
        self.env = env
        self.width = width
        self.height = height
        self.cell_size = 20
        self.grid_width = 40
        self.grid_height = 30
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Traffic Optimization Visualization")
        self.clock = pygame.time.Clock()
        
        # Fonts
        self.font_small = pygame.font.SysFont(None, 20)
        self.font_medium = pygame.font.SysFont(None, 24)
        self.font_large = pygame.font.SysFont(None, 32)
        
        # Metrics tracking
        self.metrics_history = {
            'rewards': [],
            'delays': [],
            'throughput': [],
            'on_time_rate': []
        }
        
        # Create metrics figure
        self.fig, self.axs = plt.subplots(2, 2, figsize=(6, 4), dpi=80)
        self.fig.tight_layout(pad=1.5)
        
    def update_metrics(self, reward, metrics):
        """Update metrics history
        
        Args:
            reward: Current episode reward
            metrics: Dictionary of current metrics
        """
        self.metrics_history['rewards'].append(reward)
        self.metrics_history['delays'].append(metrics.get('total_delay', 0))
        self.metrics_history['throughput'].append(metrics.get('throughput', 0))
        
        # Calculate on-time rate
        total_deliveries = metrics.get('total_deliveries', 0)
        late_deliveries = metrics.get('late_deliveries', 0)
        if total_deliveries > 0:
            on_time_rate = (total_deliveries - late_deliveries) / total_deliveries
        else:
            on_time_rate = 1.0
        self.metrics_history['on_time_rate'].append(on_time_rate)
    
    def render_metrics_charts(self):
        """Render metrics charts using matplotlib"""
        # Clear previous plots
        for ax in self.axs.flat:
            ax.clear()
        
        # Plot rewards
        self.axs[0, 0].plot(self.metrics_history['rewards'], 'b-')
        self.axs[0, 0].set_title('Rewards')
        self.axs[0, 0].set_xlabel('Episode')
        self.axs[0, 0].grid(True)
        
        # Plot delays
        self.axs[0, 1].plot(self.metrics_history['delays'], 'r-')
        self.axs[0, 1].set_title('Delay')
        self.axs[0, 1].set_xlabel('Episode')
        self.axs[0, 1].grid(True)
        
        # Plot throughput
        self.axs[1, 0].plot(self.metrics_history['throughput'], 'g-')
        self.axs[1, 0].set_title('Throughput')
        self.axs[1, 0].set_xlabel('Episode')
        self.axs[1, 0].grid(True)
        
        # Plot on-time rate
        self.axs[1, 1].plot(self.metrics_history['on_time_rate'], 'y-')
        self.axs[1, 1].set_title('On-time Rate')
        self.axs[1, 1].set_xlabel('Episode')
        self.axs[1, 1].set_ylim(0, 1.1)
        self.axs[1, 1].grid(True)
        
        # Render to surface
        self.fig.canvas.draw()
        plot_surface = pygame.image.fromstring(
            self.fig.canvas.tostring_rgb(), self.fig.canvas.get_width_height(), 'RGB')
        return plot_surface
    
    def render_grid(self):
        """Render traffic grid"""
        # Draw background
        self.screen.fill(WHITE)
        
        # Draw grid
        grid_surface = pygame.Surface((self.grid_width * self.cell_size, 
                                      self.grid_height * self.cell_size))
        grid_surface.fill(GRAY)
        
        # Draw roads
        for i in range(0, self.grid_width, 5):
            pygame.draw.line(grid_surface, BLACK, 
                           (i * self.cell_size, 0), 
                           (i * self.cell_size, self.grid_height * self.cell_size), 2)
        
        for j in range(0, self.grid_height, 5):
            pygame.draw.line(grid_surface, BLACK, 
                           (0, j * self.cell_size), 
                           (self.grid_width * self.cell_size, j * self.cell_size), 2)
        
        # Draw intersections
        for i in range(0, self.grid_width, 5):
            for j in range(0, self.grid_height, 5):
                pygame.draw.rect(grid_surface, DARK_GRAY, 
                               (i * self.cell_size - 2, j * self.cell_size - 2, 
                                4, 4))
        
        # Draw grid on screen
        self.screen.blit(grid_surface, (50, 50))
    
    def render_vehicles(self):
        """Render vehicles on the grid"""
        # Get vehicle positions from environment
        # This is a placeholder - actual implementation would use environment state
        vehicles = [
            {'x': 10, 'y': 5, 'type': 'car'},
            {'x': 15, 'y': 10, 'type': 'car'},
            {'x': 20, 'y': 15, 'type': 'delivery'},
            {'x': 25, 'y': 20, 'type': 'car'},
            {'x': 30, 'y': 25, 'type': 'delivery'}
        ]
        
        for vehicle in vehicles:
            x = 50 + vehicle['x'] * self.cell_size
            y = 50 + vehicle['y'] * self.cell_size
            
            if vehicle['type'] == 'car':
                pygame.draw.circle(self.screen, BLUE, (x, y), 4)
            else:  # delivery vehicle
                pygame.draw.circle(self.screen, GREEN, (x, y), 6)
    
    def render_traffic_signals(self):
        """Render traffic signals on the grid"""
        # Get traffic signal states from environment
        # This is a placeholder - actual implementation would use environment state
        signals = [
            {'x': 5, 'y': 5, 'state': 'green'},
            {'x': 10, 'y': 5, 'state': 'red'},
            {'x': 5, 'y': 10, 'state': 'red'},
            {'x': 10, 'y': 10, 'state': 'green'}
        ]
        
        for signal in signals:
            x = 50 + signal['x'] * self.cell_size
            y = 50 + signal['y'] * self.cell_size
            
            if signal['state'] == 'green':
                color = GREEN
            elif signal['state'] == 'yellow':
                color = YELLOW
            else:  # red
                color = RED
            
            pygame.draw.circle(self.screen, color, (x, y), 3)
    
    def render_metrics(self, metrics):
        """Render current metrics
        
        Args:
            metrics: Dictionary of current metrics
        """
        # Render metrics panel
        metrics_panel = pygame.Surface((300, 400))
        metrics_panel.fill(WHITE)
        pygame.draw.rect(metrics_panel, BLACK, (0, 0, 300, 400), 2)
        
        # Title
        title = self.font_large.render("Current Metrics", True, BLACK)
        metrics_panel.blit(title, (10, 10))
        
        # Metrics
        y_pos = 50
        for key, value in metrics.items():
            if key in ['total_delay', 'throughput', 'late_deliveries', 'fuel_consumption']:
                text = self.font_medium.render(f"{key}: {value:.2f}", True, BLACK)
                metrics_panel.blit(text, (20, y_pos))
                y_pos += 30
        
        # On-time rate
        total_deliveries = metrics.get('total_deliveries', 0)
        late_deliveries = metrics.get('late_deliveries', 0)
        if total_deliveries > 0:
            on_time_rate = (total_deliveries - late_deliveries) / total_deliveries
            text = self.font_medium.render(f"On-time Rate: {on_time_rate:.2f}", True, BLACK)
            metrics_panel.blit(text, (20, y_pos))
        
        # Render on screen
        self.screen.blit(metrics_panel, (850, 50))
        
        # Render charts
        if len(self.metrics_history['rewards']) > 1:
            charts = self.render_metrics_charts()
            self.screen.blit(charts, (850, 250))
    
    def render(self, metrics=None):
        """Render visualization
        
        Args:
            metrics: Dictionary of current metrics
        """
        if metrics is None:
            metrics = {
                'total_delay': 0,
                'throughput': 0,
                'late_deliveries': 0,
                'fuel_consumption': 0,
                'total_deliveries': 0
            }
        
        # Render components
        self.render_grid()
        self.render_vehicles()
        self.render_traffic_signals()
        self.render_metrics(metrics)
        
        # Update display
        pygame.display.flip()
        self.clock.tick(30)
    
    def close(self):
        """Close visualization"""
        pygame.quit()


class TrainingVisualizer:
    """Visualizer for training process"""
    
    def __init__(self, env):
        """Initialize training visualizer
        
        Args:
            env: Traffic environment instance
        """
        self.env = env
        self.vis = TrafficVisualization(env)
        self.running = True
        
    def visualize_episode(self, episode_num, agent):
        """Visualize a single episode
        
        Args:
            episode_num: Current episode number
            agent: RL agent
        """
        obs = self.env.reset()
        done = False
        episode_reward = 0
        step = 0
        
        while not done and self.running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    return
            
            # Get action from agent
            actions = {}
            for agent_id, agent_obs in obs.items():
                actions[agent_id] = agent.act(agent_obs, agent_id)
            
            # Step environment
            next_obs, rewards, dones, infos = self.env.step(actions)
            
            # Update metrics
            metrics = self.env.get_metrics()
            episode_reward += sum(rewards.values())
            
            # Render
            self.vis.render(metrics)
            
            # Update state
            obs = next_obs
            done = all(dones.values())
            step += 1
            
            # Add delay to make visualization visible
            time.sleep(0.1)
        
        # Update metrics history
        self.vis.update_metrics(episode_reward, self.env.get_metrics())
        
        return episode_reward
    
    def close(self):
        """Close visualizer"""
        self.vis.close()


def visualize_training(env, agent, num_episodes=10):
    """Visualize training process
    
    Args:
        env: Traffic environment instance
        agent: RL agent
        num_episodes: Number of episodes to visualize
    """
    visualizer = TrainingVisualizer(env)
    
    try:
        for episode in range(num_episodes):
            print(f"Episode {episode+1}/{num_episodes}")
            reward = visualizer.visualize_episode(episode, agent)
            print(f"Episode {episode+1} reward: {reward}")
            
            if not visualizer.running:
                break
    finally:
        visualizer.close()


def visualize_evaluation(env, agent, num_episodes=5):
    """Visualize evaluation
    
    Args:
        env: Traffic environment instance
        agent: RL agent
        num_episodes: Number of episodes to visualize
    """
    visualizer = TrainingVisualizer(env)
    
    try:
        rewards = []
        metrics_list = []
        
        for episode in range(num_episodes):
            print(f"Evaluation episode {episode+1}/{num_episodes}")
            reward = visualizer.visualize_episode(episode, agent)
            rewards.append(reward)
            metrics_list.append(env.get_metrics())
            
            if not visualizer.running:
                break
        
        # Print evaluation results
        print("\nEvaluation Results:")
        print(f"Average Reward: {np.mean(rewards):.2f}")
        
        # Average metrics
        avg_metrics = {}
        for key in metrics_list[0].keys():
            values = [m.get(key, 0) for m in metrics_list]
            avg_metrics[key] = np.mean(values)
        
        print(f"Average Delay: {avg_metrics.get('total_delay', 0):.2f}")
        print(f"Average Throughput: {avg_metrics.get('throughput', 0):.2f}")
        print(f"Average Late Deliveries: {avg_metrics.get('late_deliveries', 0):.2f}")
        
        # Calculate on-time rate
        total_deliveries = avg_metrics.get('total_deliveries', 0)
        late_deliveries = avg_metrics.get('late_deliveries', 0)
        if total_deliveries > 0:
            on_time_rate = (total_deliveries - late_deliveries) / total_deliveries
            print(f"On-time Delivery Rate: {on_time_rate:.2f}")
    
    finally:
        visualizer.close()


def main():
    """Main function"""
    try:
        # Create environment
        env = RealisticTrafficEnvironment()
        
        # Create visualization
        vis = TrafficVisualization(env)
        
        # Main loop
        running = True
        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            
            # Render
            vis.render()
            
            # Add delay
            time.sleep(0.1)
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        # Clean up
        if 'vis' in locals():
            vis.close()


if __name__ == "__main__":
    main()