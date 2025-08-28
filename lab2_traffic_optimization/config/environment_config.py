"""
Environment configuration for multi-agent traffic optimization
"""

# Grid world dimensions
GRID_WIDTH = 5
GRID_HEIGHT = 5

# Traffic simulation parameters
MAX_VEHICLES_PER_LANE = 10
VEHICLE_SPAWN_RATE = 0.3
VEHICLE_SPEED = 1.0

# Intersection configuration
NUM_INTERSECTIONS = 4
SIGNAL_PHASES = ['NS_GREEN', 'EW_GREEN', 'ALL_RED']
PHASE_DURATIONS = [5, 10, 15, 20]  # seconds
MIN_PHASE_DURATION = 5
MAX_PHASE_DURATION = 20

# Delivery system parameters
NUM_DELIVERY_VEHICLES = 3
MAX_DELIVERY_CAPACITY = 5
DELIVERY_TIME_WINDOW = 30  # minutes
MAX_ORDERS_PER_STEP = 2

# Reward function weights
REWARD_WEIGHTS = {
    'total_delay': -1.0,
    'stops': -0.1,
    'late_deliveries': -5.0,
    'fuel_co2': -0.05
}

# Environment bounds
MAX_QUEUE_LENGTH = 20
MAX_WAIT_TIME = 60  # seconds

# Observation space dimensions
INTERSECTION_OBS_DIM = 25  # queues + phases + timers + neighbors
DISPATCHER_OBS_DIM = 40   # vehicle states + orders + network summary

# Action space
INTERSECTION_ACTION_SPACE = len(SIGNAL_PHASES) * len(PHASE_DURATIONS)
DISPATCHER_ACTION_SPACE = 2  # solver call or route template selection