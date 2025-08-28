import pygame
import sys
import os
import time
import threading
import http.server
import socketserver
import webbrowser
import json
import numpy as np
from queue import Queue

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import environment and agent modules
try:
    from environment.realistic_traffic_environment import RealisticTrafficEnvironment
    from algorithms.mappo import MAPPO
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure you're running this from the project root directory")
    sys.exit(1)

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
YELLOW = (255, 255, 0)
BLUE = (0, 0, 255)
GRAY = (200, 200, 200)
DARK_GRAY = (100, 100, 100)

# Global variables for communication between threads
metrics_queue = Queue()
training_active = True
latest_metrics = {
    "episode": 0,
    "reward": 0,
    "delay": 0,
    "throughput": 0,
    "on_time_rate": 0,
    "fuel_consumption": 0,
    "rewards_history": [],
    "delays_history": [],
    "throughputs_history": [],
    "on_time_rates_history": [],
    "fuel_consumption_history": []
}

class MetricsHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        directory = os.path.dirname(os.path.abspath(__file__))
        super().__init__(*args, directory=directory, **kwargs)
    
    def log_message(self, format, *args):
        # Suppress log messages
        pass
    
    def do_GET(self):
        if self.path == '/metrics':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            
            # Send the latest metrics
            self.wfile.write(json.dumps(latest_metrics).encode())
        else:
            return super().do_GET()

def start_http_server(port=8000):
    with socketserver.TCPServer(("localhost", port), MetricsHandler) as httpd:
        print(f"Server started at http://localhost:{port}")
        print("Dashboard available at http://localhost:{port}/dashboard.html")
        print("Press Ctrl+C to stop the server")
        httpd.serve_forever()

def open_browser(port=8000):
    # Wait a moment for the server to start
    time.sleep(1)
    webbrowser.open(f"http://localhost:{port}/dashboard.html")

class TrafficVisualizer:
    def __init__(self, width=800, height=600):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Traffic Optimization Visualization")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 16)
        self.large_font = pygame.font.SysFont('Arial', 24, bold=True)
        
        # Grid parameters
        self.grid_size = 40  # Size of each grid cell in pixels
        self.grid_width = 10  # Number of grid cells horizontally
        self.grid_height = 10  # Number of grid cells vertically
        self.grid_offset_x = 50  # Offset from left edge
        self.grid_offset_y = 50  # Offset from top edge
        
        # Traffic light states
        self.traffic_lights = {}
        
        # Vehicle positions
        self.vehicles = []
        
        # Metrics
        self.episode = 0
        self.reward = 0
        self.delay = 0
        self.throughput = 0
        self.on_time_rate = 0
        self.fuel_consumption = 0
    
    def update_traffic_lights(self, traffic_light_states):
        self.traffic_lights = traffic_light_states
    
    def update_vehicles(self, vehicle_positions):
        self.vehicles = vehicle_positions
    
    def update_metrics(self, episode, reward, delay, throughput, on_time_rate, fuel_consumption):
        self.episode = episode
        self.reward = reward
        self.delay = delay
        self.throughput = throughput
        self.on_time_rate = on_time_rate
        self.fuel_consumption = fuel_consumption
        
        # Update global metrics for the web dashboard
        global latest_metrics
        latest_metrics["episode"] = episode
        latest_metrics["reward"] = reward
        latest_metrics["delay"] = delay
        latest_metrics["throughput"] = throughput
        latest_metrics["on_time_rate"] = on_time_rate
        latest_metrics["fuel_consumption"] = fuel_consumption
        
        # Append to history
        latest_metrics["rewards_history"].append(reward)
        latest_metrics["delays_history"].append(delay)
        latest_metrics["throughputs_history"].append(throughput)
        latest_metrics["on_time_rates_history"].append(on_time_rate)
        latest_metrics["fuel_consumption_history"].append(fuel_consumption)
    
    def draw_grid(self):
        # Draw background
        pygame.draw.rect(self.screen, GRAY, 
                        (self.grid_offset_x, self.grid_offset_y, 
                         self.grid_width * self.grid_size, 
                         self.grid_height * self.grid_size))
        
        # Draw grid lines
        for i in range(self.grid_width + 1):
            x = self.grid_offset_x + i * self.grid_size
            pygame.draw.line(self.screen, BLACK, 
                            (x, self.grid_offset_y), 
                            (x, self.grid_offset_y + self.grid_height * self.grid_size), 1)
        
        for i in range(self.grid_height + 1):
            y = self.grid_offset_y + i * self.grid_size
            pygame.draw.line(self.screen, BLACK, 
                            (self.grid_offset_x, y), 
                            (self.grid_offset_x + self.grid_width * self.grid_size, y), 1)
        
        # Draw roads (simplified)
        road_width = 20
        
        # Horizontal roads
        for i in [2, 5, 8]:
            y = self.grid_offset_y + i * self.grid_size - road_width // 2
            pygame.draw.rect(self.screen, DARK_GRAY, 
                            (self.grid_offset_x, y, 
                             self.grid_width * self.grid_size, road_width))
        
        # Vertical roads
        for i in [2, 5, 8]:
            x = self.grid_offset_x + i * self.grid_size - road_width // 2
            pygame.draw.rect(self.screen, DARK_GRAY, 
                            (x, self.grid_offset_y, 
                             road_width, self.grid_height * self.grid_size))
    
    def draw_traffic_lights(self):
        # Draw traffic lights at intersections
        for intersection, state in self.traffic_lights.items():
            # Parse intersection coordinates
            try:
                x, y = map(int, intersection.split('_')[1:])
                # Convert to pixel coordinates
                px = self.grid_offset_x + x * self.grid_size
                py = self.grid_offset_y + y * self.grid_size
                
                # Draw traffic light
                if state == 0:  # North-South green
                    # NS green
                    pygame.draw.circle(self.screen, GREEN, (px, py - 10), 5)
                    pygame.draw.circle(self.screen, GREEN, (px, py + 10), 5)
                    # EW red
                    pygame.draw.circle(self.screen, RED, (px - 10, py), 5)
                    pygame.draw.circle(self.screen, RED, (px + 10, py), 5)
                else:  # East-West green
                    # NS red
                    pygame.draw.circle(self.screen, RED, (px, py - 10), 5)
                    pygame.draw.circle(self.screen, RED, (px, py + 10), 5)
                    # EW green
                    pygame.draw.circle(self.screen, GREEN, (px - 10, py), 5)
                    pygame.draw.circle(self.screen, GREEN, (px + 10, py), 5)
            except (ValueError, IndexError):
                continue
    
    def draw_vehicles(self):
        # Draw vehicles
        for vehicle in self.vehicles:
            try:
                x, y = vehicle['position']
                # Convert to pixel coordinates
                px = self.grid_offset_x + x * self.grid_size
                py = self.grid_offset_y + y * self.grid_size
                
                # Draw vehicle
                if vehicle.get('type') == 'delivery':
                    color = BLUE
                    size = 8
                else:
                    color = YELLOW
                    size = 6
                
                pygame.draw.circle(self.screen, color, (px, py), size)
            except (KeyError, ValueError, TypeError):
                continue
    
    def draw_metrics(self):
        # Draw metrics panel
        metrics_x = 10
        metrics_y = self.grid_offset_y + self.grid_height * self.grid_size + 20
        
        # Draw episode info
        episode_text = self.large_font.render(f"Episode: {self.episode}", True, BLACK)
        self.screen.blit(episode_text, (metrics_x, metrics_y))
        
        # Draw metrics
        metrics_y += 30
        reward_text = self.font.render(f"Reward: {self.reward:.2f}", True, BLACK)
        self.screen.blit(reward_text, (metrics_x, metrics_y))
        
        metrics_y += 20
        delay_text = self.font.render(f"Delay: {self.delay:.2f}", True, BLACK)
        self.screen.blit(delay_text, (metrics_x, metrics_y))
        
        metrics_y += 20
        throughput_text = self.font.render(f"Throughput: {self.throughput:.2f}", True, BLACK)
        self.screen.blit(throughput_text, (metrics_x, metrics_y))
        
        metrics_y += 20
        on_time_text = self.font.render(f"On-time Rate: {self.on_time_rate:.2f}", True, BLACK)
        self.screen.blit(on_time_text, (metrics_x, metrics_y))
        
        metrics_y += 20
        fuel_text = self.font.render(f"Fuel Consumption: {self.fuel_consumption:.2f}", True, BLACK)
        self.screen.blit(fuel_text, (metrics_x, metrics_y))
    
    def draw(self):
        # Fill background
        self.screen.fill(WHITE)
        
        # Draw components
        self.draw_grid()
        self.draw_traffic_lights()
        self.draw_vehicles()
        self.draw_metrics()
        
        # Update display
        pygame.display.flip()
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
        return True

def run_training(env, agent, visualizer, num_episodes=5):
    global training_active
    
    for episode in range(num_episodes):
        if not training_active:
            break
            
        print(f"Episode {episode+1}/{num_episodes}")
        obs = env.reset()
        done = False
        episode_reward = 0
        step = 0
        
        # Extract initial traffic light states and vehicle positions
        visualizer.update_traffic_lights(env.get_traffic_light_states())
        visualizer.update_vehicles(env.get_vehicle_positions())
        
        while not done and training_active:
            # Get actions
            actions = agent.act(obs)
            
            # Take step in environment
            next_obs, rewards, dones, infos = env.step(actions)
            
            # Update visualization
            visualizer.update_traffic_lights(env.get_traffic_light_states())
            visualizer.update_vehicles(env.get_vehicle_positions())
            
            # Training step for agent
            agent.learn(obs, actions, rewards, next_obs, dones)
            
            # Update state
            obs = next_obs
            episode_reward += sum(rewards.values())
            done = all(dones.values())
            step += 1
            
            # Sleep to control simulation speed
            time.sleep(0.05)
        
        # Episode complete, update metrics
        avg_delay = env.get_average_delay()
        throughput = env.get_throughput()
        on_time_rate = env.get_on_time_delivery_rate()
        fuel_consumption = env.get_fuel_consumption()
        
        visualizer.update_metrics(
            episode + 1,
            episode_reward,
            avg_delay,
            throughput,
            on_time_rate,
            fuel_consumption
        )
        
        print(f"Episode {episode+1} complete:")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Delay: {avg_delay:.2f}")
        print(f"  Throughput: {throughput:.2f}")
        print(f"  On-time Rate: {on_time_rate:.2f}")
        print(f"  Fuel Consumption: {fuel_consumption:.2f}")
    
    training_active = False

def run_visualization_thread(visualizer):
    global training_active
    
    running = True
    while running and training_active:
        running = visualizer.handle_events()
        visualizer.draw()
        visualizer.clock.tick(30)  # 30 FPS
    
    training_active = False
    pygame.quit()

def main(num_episodes=5, port=8000):
    global training_active
    
    # Create environment
    env = RealisticTrafficEnvironment()
    
    # Create agent
    agent = MAPPO(env)
    
    # Create visualizer
    visualizer = TrafficVisualizer()
    
    # Start HTTP server in a separate thread
    server_thread = threading.Thread(target=start_http_server, args=(port,))
    server_thread.daemon = True
    server_thread.start()
    
    # Open browser
    browser_thread = threading.Thread(target=open_browser, args=(port,))
    browser_thread.daemon = True
    browser_thread.start()
    
    # Start visualization in a separate thread
    vis_thread = threading.Thread(target=run_visualization_thread, args=(visualizer,))
    vis_thread.daemon = True
    vis_thread.start()
    
    try:
        # Run training in the main thread
        run_training(env, agent, visualizer, num_episodes)
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
        training_active = False
    
    # Wait for visualization thread to finish
    vis_thread.join(timeout=1)
    
    print("Training complete.")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run integrated traffic optimization visualization")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run")
    parser.add_argument("--port", type=int, default=8000, help="Port for the web server")
    
    args = parser.parse_args()
    main(args.episodes, args.port)