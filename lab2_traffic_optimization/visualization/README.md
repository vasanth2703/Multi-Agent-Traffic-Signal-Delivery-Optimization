# Traffic Optimization Visualization

This directory contains visualization tools for the traffic optimization project. These tools allow you to visualize the traffic environment, training process, and performance metrics.

## Components

### 1. Traffic Visualization

The `traffic_visualization.py` file provides a Pygame-based visualization of the traffic environment. It renders the traffic grid, vehicles, traffic signals, and training metrics in real-time.

### 2. Dashboard

The `dashboard.html` file provides a web-based dashboard for visualizing performance metrics. It shows key metrics such as average delay, throughput, on-time delivery rate, and fuel consumption, along with comparison charts between MAPPO and static timing.

## Usage

### Running the Traffic Visualization

To run the traffic visualization, use the `run_visualization.py` script in the project root directory:

```bash
python run_visualization.py --mode train --episodes 5
```

Options:
- `--mode`: Visualization mode (train, eval, or demo)
- `--episodes`: Number of episodes to visualize
- `--model_path`: Path to model file for evaluation mode
- `--render_delay`: Delay between frames in seconds

### Running the Dashboard

To run the web dashboard, use the `run_dashboard.py` script in the project root directory:

```bash
python run_dashboard.py --port 8000
```

Options:
- `--port`: Port to run the dashboard server on (default: 8000)

After running the script, the dashboard will be available at http://localhost:8000/dashboard.html

## Implementation Details

### Traffic Visualization

The traffic visualization uses Pygame to render the traffic environment. It shows:

- Traffic grid with roads and intersections
- Traffic signals with current state (red/green)
- Vehicles (regular and delivery)
- Real-time metrics (reward, delay, throughput, on-time rate)
- Training progress charts

### Dashboard

The dashboard uses HTML, CSS, and JavaScript with Chart.js to display:

- Key performance metrics
- Performance comparison between MAPPO and static timing
- Training progress charts

## Dependencies

- Pygame: For traffic visualization
- Matplotlib: For plotting metrics
- Chart.js: For dashboard charts
- Python's built-in HTTP server: For serving the dashboard