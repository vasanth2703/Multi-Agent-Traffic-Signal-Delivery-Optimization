import pygame
import numpy as np
import sys
import os
import time
import matplotlib
matplotlib.use('Agg')  # Use Agg backend to avoid conflicts with Pygame
import matplotlib.pyplot as plt
import matplotlib.backends.backend_agg as agg

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import environment and agent modules
try:
    from environment.traffic_env import RealisticTrafficEnvironment
    from agents.mappo import MAPPO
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

class TrafficVisualizer:
    def __init__(self, width=1200, height=800):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Traffic Optimization Visualization")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 16)
        self.large_font = pygame.font.SysFont('Arial', 24, bold=True)
        
        # Grid parameters
        self.grid_size = 50  # Size of each grid cell in pixels
        self.grid_width = 10  # Number of grid cells horizontally
        self.grid_height = 10  # Number of grid cells vertically
        self.grid_offset_x = 50  # Offset from left edge
        self.grid_offset_y = 50  # Offset from top edge
        
        # Metrics tracking
        self.rewards = []
        self.delays = []
        self.throughputs = []
        self.on_time_rates = []
        self.episode_count = 0
        
        # Metrics display area
        self.metrics_x = self.grid_offset_x + self.grid_width * self.grid_size + 50
        self.metrics_y = self.grid_offset_y
        self.metrics_width = self.width - self.metrics_x - 20
        self.metrics_height = self.height - 2 * self.grid_offset_y
        
        # Initialize plot surfaces
        self.reward_plot_surface = None
        self.delay_plot_surface = None
        self.throughput_plot_surface = None
        self.on_time_plot_surface = None
        
        # Traffic light states
        self.traffic_lights = {}
        
        # Vehicle positions
        self.vehicles = []
        
    def update_metrics(self, reward, delay, throughput, on_time_rate):
        self.rewards.append(reward)
        self.delays.append(delay)
        self.throughputs.append(throughput)
        self.on_time_rates.append(on_time_rate)
        self.episode_count += 1
        
        # Update plots
        self.update_plots()
    
    def update_plots(self):
        # Create episode numbers for x-axis
        episodes = list(range(1, self.episode_count + 1))
        
        # Reward plot
        plt.figure(figsize=(4, 3), dpi=80)
        plt.plot(episodes, self.rewards, 'b-')
        plt.title('Average Reward')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.tight_layout()
        canvas = agg.FigureCanvasAgg(plt.gcf())
        canvas.draw()
        renderer = canvas.get_renderer()
        raw_data = renderer.tostring_rgb()
        size = canvas.get_width_height()
        self.reward_plot_surface = pygame.image.fromstring(raw_data, size, "RGB")
        plt.close()
        
        # Delay plot
        plt.figure(figsize=(4, 3), dpi=80)
        plt.plot(episodes, self.delays, 'r-')
        plt.title('Average Delay')
        plt.xlabel('Episode')
        plt.ylabel('Delay')
        plt.tight_layout()
        canvas = agg.FigureCanvasAgg(plt.gcf())
        canvas.draw()
        renderer = canvas.get_renderer()
        raw_data = renderer.tostring_rgb()
        size = canvas.get_width_height()
        self.delay_plot_surface = pygame.image.fromstring(raw_data, size, "RGB")
        plt.close()
        
        # Throughput plot
        plt.figure(figsize=(4, 3), dpi=80)
        plt.plot(episodes, self.throughputs, 'g-')
        plt.title('Throughput')
        plt.xlabel('Episode')
        plt.ylabel('Vehicles')
        plt.tight_layout()
        canvas = agg.FigureCanvasAgg(plt.gcf())
        canvas.draw()
        renderer = canvas.get_renderer()
        raw_data = renderer.tostring_rgb()
        size = canvas.get_width_height()
        self.throughput_plot_surface = pygame.image.fromstring(raw_data, size, "RGB")
        plt.close()
        
        # On-time rate plot
        plt.figure(figsize=(4, 3), dpi=80)
        plt.plot(episodes, self.on_time_rates, 'y-')
        plt.title('On-time Delivery Rate')
        plt.xlabel('Episode')
        plt.ylabel('Rate')
        plt.ylim(0, 1.1)
        plt.tight_layout()
        canvas = agg.FigureCanvasAgg(plt.gcf())
        canvas.draw()
        renderer = canvas.get_renderer()
        raw_data = renderer.tostring_rgb()
        size = canvas.get_width_height()
        self.on_time_plot_surface = pygame.image.fromstring(raw_data, size, "RGB")
        plt.close()
    
    def update_traffic_lights(self, traffic_light_states):
        self.traffic_lights = traffic_light_states
    
    def update_vehicles(self, vehicle_positions):
        self.vehicles = vehicle_positions
    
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
        road_width = 30
        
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
        # Draw metrics panel background
        pygame.draw.rect(self.screen, WHITE, 
                        (self.metrics_x, self.metrics_y, 
                         self.metrics_width, self.metrics_height))
        
        # Draw title
        title = self.large_font.render("Training Metrics", True, BLACK)
        self.screen.blit(title, (self.metrics_x + 10, self.metrics_y + 10))
        
        # Draw episode counter
        episode_text = self.font.render(f"Episode: {self.episode_count}", True, BLACK)
        self.screen.blit(episode_text, (self.metrics_x + 10, self.metrics_y + 40))
        
        # Draw current metrics
        if self.rewards:
            reward_text = self.font.render(f"Current Reward: {self.rewards[-1]:.2f}", True, BLACK)
            self.screen.blit(reward_text, (self.metrics_x + 10, self.metrics_y + 60))
        
        if self.delays:
            delay_text = self.font.render(f"Current Delay: {self.delays[-1]:.2f}", True, BLACK)
            self.screen.blit(delay_text, (self.metrics_x + 10, self.metrics_y + 80))
        
        if self.throughputs:
            throughput_text = self.font.render(f"Current Throughput: {self.throughputs[-1]:.2f}", True, BLACK)
            self.screen.blit(throughput_text, (self.metrics_x + 10, self.metrics_y + 100))
        
        if self.on_time_rates:
            on_time_text = self.font.render(f"On-time Rate: {self.on_time_rates[-1]:.2f}", True, BLACK)
            self.screen.blit(on_time_text, (self.metrics_x + 10, self.metrics_y + 120))
        
        # Draw plots
        plot_y = self.metrics_y + 150
        plot_spacing = 10
        
        if self.reward_plot_surface:
            self.screen.blit(self.reward_plot_surface, (self.metrics_x + 10, plot_y))
            plot_y += self.reward_plot_surface.get_height() + plot_spacing
        
        if self.delay_plot_surface:
            self.screen.blit(self.delay_plot_surface, (self.metrics_x + 10, plot_y))
            plot_y += self.delay_plot_surface.get_height() + plot_spacing
        
        if self.throughput_plot_surface:
            self.screen.blit(self.throughput_plot_surface, (self.metrics_x + 10, plot_y))
            plot_y += self.throughput_plot_surface.get_height() + plot_spacing
        
        if self.on_time_plot_surface:
            self.screen.blit(self.on_time_plot_surface, (self.metrics_x + 10, plot_y))
    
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
    
    def run_simulation(self, env, agent=None, num_episodes=5, mode='train'):
        """Run the simulation with visualization
        
        Args:
            env: The traffic environment
            agent: The MAPPO agent (optional, for training and evaluation)
            num_episodes: Number of episodes to run
            mode: 'train', 'eval', or 'demo'
        """
        running = True
        
        for episode in range(num_episodes):
            if not running:
                break
                
            print(f"Episode {episode+1}/{num_episodes}")
            obs = env.reset()
            done = False
            episode_reward = 0
            step = 0
            
            # Extract initial traffic light states and vehicle positions
            self.update_traffic_lights(env.get_traffic_light_states())
            self.update_vehicles(env.get_vehicle_positions())
            
            while not done and running:
                # Handle pygame events
                running = self.handle_events()
                if not running:
                    break
                
                # Get actions
                if mode == 'train' or mode == 'eval':
                    if agent is not None:
                        actions = agent.act(obs)
                    else:
                        # Random actions if no agent provided
                        actions = {agent_id: env.action_space.sample() for agent_id in obs.keys()}
                else:  # Demo mode - static timing
                    actions = {}
                    for agent_id in obs.keys():
                        # Simple static timing: change every 10 steps
                        actions[agent_id] = 1 if (step // 10) % 2 == 0 else 0
                
                # Take step in environment
                next_obs, rewards, dones, infos = env.step(actions)
                
                # Update visualization
                self.update_traffic_lights(env.get_traffic_light_states())
                self.update_vehicles(env.get_vehicle_positions())
                self.draw()
                
                # Training step for agent
                if mode == 'train' and agent is not None:
                    agent.learn(obs, actions, rewards, next_obs, dones)
                
                # Update state
                obs = next_obs
                episode_reward += sum(rewards.values())
                done = all(dones.values())
                step += 1
                
                # Control visualization speed
                self.clock.tick(10)  # 10 FPS
            
            # Episode complete, update metrics
            avg_delay = env.get_average_delay()
            throughput = env.get_throughput()
            on_time_rate = env.get_on_time_delivery_rate()
            
            self.update_metrics(
                episode_reward,
                avg_delay,
                throughput,
                on_time_rate
            )
            
            print(f"Episode {episode+1} complete:")
            print(f"  Reward: {episode_reward:.2f}")
            print(f"  Delay: {avg_delay:.2f}")
            print(f"  Throughput: {throughput:.2f}")
            print(f"  On-time Rate: {on_time_rate:.2f}")
        
        # Keep the visualization open until user closes it
        while running:
            running = self.handle_events()
            self.draw()
            self.clock.tick(30)
        
        pygame.quit()

# Example usage
def main():
    # Create environment
    env = RealisticTrafficEnvironment()
    
    # Create agent
    agent = MAPPO(env)
    
    # Create visualizer
    visualizer = TrafficVisualizer()
    
    # Run visualization
    visualizer.run_simulation(env, agent, num_episodes=5, mode='train')

if __name__ == "__main__":
    main()