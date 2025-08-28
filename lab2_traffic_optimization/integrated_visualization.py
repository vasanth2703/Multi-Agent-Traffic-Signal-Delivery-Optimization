import os
import sys
import time
import threading
import json
import numpy as np
import pygame
import matplotlib.pyplot as plt
from http.server import HTTPServer, SimpleHTTPRequestHandler
import webbrowser
import argparse
import socket
from socketserver import ThreadingMixIn

# Add the project root directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from environment.traffic_environment import TrafficEnvironment
from algorithms.mappo import MAPPO

# Global variables for metrics tracking
metrics = {
    "episode": 0,
    "reward": 0,
    "delay": 0,
    "throughput": 0,
    "on_time_rate": 0,
    "fuel_consumption": 0,
    "rewards_history": [],
    "delays_history": [],
    "throughputs_history": [],
    "on_time_rates_history": []
}

# Static timing baseline values
static_timing_values = {
    "reward": 15543591.34,
    "delay": 212553.75,
    "throughput": 324.80,
    "on_time_rate": 0.80,
    "fuel_consumption": 4532.38
}

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
YELLOW = (255, 255, 0)
BLUE = (0, 0, 255)
GRAY = (200, 200, 200)

class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle requests in a separate thread."""
    pass

class MetricsHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        # Set the directory to serve files from
        self.directory = os.path.dirname(os.path.abspath(__file__))
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        if self.path == '/metrics':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(metrics).encode())
        else:
            return super().do_GET()

class TrafficVisualizer:
    def __init__(self, env, cell_size=20, grid_width=800, grid_height=600):
        self.env = env
        self.cell_size = cell_size
        self.grid_width = grid_width
        self.grid_height = grid_height
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.grid_width, self.grid_height))
        pygame.display.set_caption("Traffic Optimization Visualization")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)
        
        # Calculate grid dimensions
        self.grid_cols = self.env.grid_width
        self.grid_rows = self.env.grid_height
        
        # Calculate cell size to fit the grid in the window
        self.cell_size = min(
            self.grid_width // self.grid_cols,
            self.grid_height // self.grid_rows
        )
        
        # Calculate grid offset to center it in the window
        self.grid_offset_x = (self.grid_width - self.grid_cols * self.cell_size) // 2
        self.grid_offset_y = (self.grid_height - self.grid_rows * self.cell_size) // 2
    
    def draw_grid(self):
        # Draw the grid background
        self.screen.fill(BLACK)
        
        # Draw grid cells
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                rect = pygame.Rect(
                    self.grid_offset_x + col * self.cell_size,
                    self.grid_offset_y + row * self.cell_size,
                    self.cell_size,
                    self.cell_size
                )
                
                # Check if the cell is a road (part of the road network)
                if (row, col) in self.env.road_network:  # Road cell
                    pygame.draw.rect(self.screen, GRAY, rect)
                else:  # Non-road cell
                    pygame.draw.rect(self.screen, BLACK, rect)
                
                # Draw grid lines
                pygame.draw.rect(self.screen, WHITE, rect, 1)
    
    def draw_traffic_signals(self):
        # Draw intersections instead of traffic signals
        for i, intersection in enumerate(self.env.intersections):
            # Assuming intersections have a position attribute
            if hasattr(intersection, 'position'):
                row, col = intersection.position
                signal_rect = pygame.Rect(
                    self.grid_offset_x + col * self.cell_size,
                    self.grid_offset_y + row * self.cell_size,
                self.cell_size,
                self.cell_size
            )
            
            # Draw signal based on current phase (assuming intersections have a current_phase attribute)
            if hasattr(intersection, 'current_phase'):
                if intersection.current_phase == 0:  # North-South green
                    # Draw vertical green, horizontal red
                    pygame.draw.line(self.screen, GREEN, 
                                   (signal_rect.centerx, signal_rect.top),
                                   (signal_rect.centerx, signal_rect.bottom), 3)
                    pygame.draw.line(self.screen, RED, 
                                   (signal_rect.left, signal_rect.centery),
                                   (signal_rect.right, signal_rect.centery), 3)
                else:  # East-West green
                    # Draw horizontal green, vertical red
                    pygame.draw.line(self.screen, RED, 
                                   (signal_rect.centerx, signal_rect.top),
                               (signal_rect.centerx, signal_rect.bottom), 3)
                pygame.draw.line(self.screen, GREEN, 
                               (signal_rect.left, signal_rect.centery),
                               (signal_rect.right, signal_rect.centery), 3)
    
    def draw_vehicles(self):
        for vehicle in self.env.vehicles:
            # Vehicles are dictionaries, not objects
            if 'position' in vehicle:
                row, col = vehicle['position']
                vehicle_rect = pygame.Rect(
                    self.grid_offset_x + col * self.cell_size + self.cell_size // 4,
                    self.grid_offset_y + row * self.cell_size + self.cell_size // 4,
                    self.cell_size // 2,
                    self.cell_size // 2
                )
                
                # Color based on vehicle status
                if vehicle.get('wait_time', 0) > 0:  # Waiting at signal
                    color = RED
                else:  # Moving
                    color = GREEN
                
                pygame.draw.rect(self.screen, color, vehicle_rect)
    
    def draw_metrics(self, episode, reward, delay, throughput, on_time_rate):
        # Draw metrics text
        metrics_text = [
            f"Episode: {episode}",
            f"Reward: {reward:.2f}",
            f"Avg Delay: {delay:.2f}",
            f"Throughput: {throughput:.2f}",
            f"On-time Rate: {on_time_rate:.2f}"
        ]
        
        for i, text in enumerate(metrics_text):
            text_surface = self.font.render(text, True, WHITE)
            self.screen.blit(text_surface, (10, 10 + i * 25))
    
    def update(self, episode, reward, delay, throughput, on_time_rate):
        self.draw_grid()
        self.draw_traffic_signals()
        self.draw_vehicles()
        self.draw_metrics(episode, reward, delay, throughput, on_time_rate)
        
        pygame.display.flip()
        self.clock.tick(30)  # 30 FPS
    
    def check_quit(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
        return False

def find_free_port():
    """Find a free port to use for the HTTP server"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]

def start_http_server(port):
    """Start the HTTP server to serve the dashboard"""
    server = ThreadingHTTPServer(('', port), MetricsHandler)
    print(f"Server started at http://localhost:{port}")
    server_thread = threading.Thread(target=server.serve_forever)
    server_thread.daemon = True
    server_thread.start()
    return server

def open_browser(port):
    """Open the dashboard in a web browser"""
    url = f"http://localhost:{port}/visualization/dashboard.html"
    webbrowser.open(url)

def run_training_with_visualization(num_episodes=20, eval_interval=5):
    """Run training with visualization"""
    global metrics
    
    # Create environment and agent
    env = TrafficEnvironment()
    
    # Import required dimensions from config
    from config.environment_config import (
        INTERSECTION_OBS_DIM, DISPATCHER_OBS_DIM,
        INTERSECTION_ACTION_SPACE, DISPATCHER_ACTION_SPACE
    )
    
    # Prepare dimensions for MAPPO
    obs_dims = {
        'intersections': INTERSECTION_OBS_DIM,
        'dispatcher': DISPATCHER_OBS_DIM
    }
    
    action_dims = {
        'intersections': INTERSECTION_ACTION_SPACE,
        'dispatcher': DISPATCHER_ACTION_SPACE
    }
    
    # Create MAPPO agent with proper parameters
    agent = MAPPO(obs_dims, action_dims)
    
    # Create visualizer
    visualizer = TrafficVisualizer(env)
    
    # Training loop
    for episode in range(1, num_episodes + 1):
        state = env.reset()
        print("State:", state)
        done = False
        episode_reward = 0
        step = 0
        
        while not done:
            # Get action from agent
            action, _ = agent.get_actions(state, deterministic=False)
            print("Action:", action)
            
            # Create default action structure if agent returns empty action
            if not action or 'intersections' not in action:
                action = {
                    'intersections': [0] * len(env.intersections),  # Default to action 0 for all intersections
                    'dispatcher': 0  # Default dispatcher action
                }
            
            # Take action in environment
            next_state, reward, done, _, info = env.step(action)
            
            # Store experience in agent's memory
            # Create a log_probs dictionary with the same structure as action
            log_probs = {
                'intersections': [0.0] * len(action['intersections']),  # Default log_probs
                'dispatcher': 0.0  # Default dispatcher log_prob
            }
            
            # Create rewards dictionary with the same structure as action
            rewards_dict = {
                'intersections': [reward] * len(action['intersections']),  # Same reward for all intersections
                'dispatcher': reward,  # Same reward for dispatcher
                'global': reward
            }
            
            agent.store_experience(state, action, rewards_dict, next_state, done, log_probs)
            
            # Update state and reward
            state = next_state
            # Use global reward if reward is a dictionary, otherwise use the reward directly
            if isinstance(reward, dict) and 'global' in reward:
                episode_reward += reward['global']
            else:
                # If no global reward, use average of intersection rewards or 0
                episode_reward += 0
            step += 1
            
            # Update metrics
            current_delay = info.get('average_delay', 0)
            current_throughput = info.get('throughput', 0)
            current_on_time_rate = info.get('on_time_rate', 0)
            current_fuel = info.get('fuel_consumption', 0)
            
            # Update visualization
            visualizer.update(
                episode, 
                episode_reward, 
                current_delay, 
                current_throughput, 
                current_on_time_rate
            )
            
            # Check for quit event
            if visualizer.check_quit():
                pygame.quit()
                return
            
            # Slow down simulation for visualization
            time.sleep(0.05)
        
        # Update agent
        agent.update()
        
        # Update metrics for dashboard
        metrics["episode"] = episode
        metrics["reward"] = episode_reward
        metrics["delay"] = info.get('average_delay', 0)
        metrics["throughput"] = info.get('throughput', 0)
        metrics["on_time_rate"] = info.get('on_time_rate', 0)
        metrics["fuel_consumption"] = info.get('fuel_consumption', 0)
        
        # Update history
        metrics["rewards_history"].append(episode_reward)
        metrics["delays_history"].append(info.get('average_delay', 0))
        metrics["throughputs_history"].append(info.get('throughput', 0))
        metrics["on_time_rates_history"].append(info.get('on_time_rate', 0))
        
        print(f"Episode {episode}/{num_episodes}, Reward: {episode_reward:.2f}, "
              f"Delay: {info.get('average_delay', 0):.2f}, "
              f"Throughput: {info.get('throughput', 0):.2f}, "
              f"On-time Rate: {info.get('on_time_rate', 0):.2f}")
        
        # Evaluate agent periodically
        if episode % eval_interval == 0:
            eval_reward = evaluate_agent(agent, env, visualizer)
            print(f"Evaluation at episode {episode}: {eval_reward:.2f}")
    
    pygame.quit()

def evaluate_agent(agent, env, visualizer, num_episodes=2):
    """Evaluate the agent"""
    total_reward = 0
    
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            # Get action from agent (without exploration)
            action, _ = agent.get_actions(state, deterministic=True)
            
            # Take action in environment
            next_state, reward, done, _, info = env.step(action)
            
            # Update state and reward
            state = next_state
            # Handle reward that might be a dictionary
            if isinstance(reward, dict) and 'global' in reward:
                episode_reward += reward['global']
            elif isinstance(reward, (int, float)):
                episode_reward += reward
            else:
                # Default to 0 if reward format is unexpected
                episode_reward += 0
            
            # Update metrics
            current_delay = info.get('average_delay', 0)
            current_throughput = info.get('throughput', 0)
            current_on_time_rate = info.get('on_time_rate', 0)
            
            # Update visualization
            visualizer.update(
                -1,  # Evaluation episode
                episode_reward, 
                current_delay, 
                current_throughput, 
                current_on_time_rate
            )
            
            # Check for quit event
            if visualizer.check_quit():
                pygame.quit()
                return 0
            
            # Slow down simulation for visualization
            time.sleep(0.05)
        
        total_reward += episode_reward
    
    return total_reward / num_episodes

def main():
    parser = argparse.ArgumentParser(description='Integrated Traffic Optimization Visualization')
    parser.add_argument('--episodes', type=int, default=20, help='Number of training episodes')
    parser.add_argument('--eval-interval', type=int, default=5, help='Evaluation interval')
    parser.add_argument('--port', type=int, default=0, help='HTTP server port (0 for auto)')
    args = parser.parse_args()
    
    # Find a free port if not specified
    port = args.port if args.port > 0 else find_free_port()
    
    # Start HTTP server
    server = start_http_server(port)
    
    # Open dashboard in browser
    threading.Thread(target=open_browser, args=(port,)).start()
    
    try:
        # Run training with visualization
        run_training_with_visualization(args.episodes, args.eval_interval)
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        # Shutdown server
        server.shutdown()

if __name__ == "__main__":
    main()