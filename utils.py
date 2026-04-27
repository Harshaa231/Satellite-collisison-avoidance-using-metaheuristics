"""
Utility functions and configuration for satellite collision avoidance
"""

import numpy as np
from typing import Tuple, Dict

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

class Config:
    """Configuration class for simulation parameters"""
    
    # Simulation parameters
    TIME_STEP = 10.0  # seconds
    SIMULATION_DURATION = 3600.0  # 1 hour in seconds
    COLLISION_THRESHOLD = 100.0  # meters (NASA/ESA standard warning threshold)
    CRITICAL_THRESHOLD = 50.0  # meters (immediate action required)
    
    # Orbital parameters
    EARTH_RADIUS = 6371e3  # meters
    ORBITAL_ALTITUDE = 500e3  # 500 km altitude
    ORBITAL_RADIUS = EARTH_RADIUS + ORBITAL_ALTITUDE
    MU = 3.986e14  # Earth gravitational parameter (m^3/s^2)
    
    # Maneuver constraints
    MAX_DELTA_V = 10.0  # m/s (increased for more aggressive avoidance)
    MIN_DELTA_V = 0.5  # m/s (minimum effective maneuver - INCREASED FOR VISIBILITY)
    
    # Uncertainty parameters
    DEBRIS_POSITION_UNCERTAINTY = 100.0  # meters (realistic tracking uncertainty)
    NUM_UNCERTAINTY_SAMPLES = 20  # Reduced for faster computation during optimization
    
    # Optimization parameters - GA (IMPROVED)
    GA_POPULATION_SIZE = 60  # Larger population for better exploration
    GA_GENERATIONS = 50  # Reduced for faster testing
    GA_CROSSOVER_RATE = 0.85  # Higher crossover for better exploration
    GA_MUTATION_RATE = 0.25  # INCREASED mutation for diversity
    GA_ELITE_SIZE = 6  # Keep more elite solutions
    
    # Optimization parameters - PSO (IMPROVED)
    PSO_POPULATION_SIZE = 50  # Larger swarm
    PSO_ITERATIONS = 50  # Reduced for faster testing
    PSO_INERTIA_WEIGHT = 0.6  # Reduced for better exploitation
    PSO_COGNITIVE_COEFF = 2.0  # Increased individual learning
    PSO_SOCIAL_COEFF = 2.0  # Increased social learning
    
    # Multi-objective weights (IMPROVED BALANCE)
    WEIGHT_SAFETY = 0.7  # Higher priority on safety
    WEIGHT_FUEL = 0.3  # Lower priority on fuel efficiency

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def orbital_velocity(radius: float) -> float:
    """
    Calculate orbital velocity at given radius
    
    Args:
        radius: Orbital radius in meters
        
    Returns:
        Orbital velocity in m/s
    """
    return np.sqrt(Config.MU / radius)


def propagate_orbit(position: np.ndarray, velocity: np.ndarray, 
                    time_steps: int, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple 2D orbital propagation using velocity Verlet integration
    
    Args:
        position: Initial position [x, y] in meters
        velocity: Initial velocity [vx, vy] in m/s
        time_steps: Number of time steps
        dt: Time step in seconds
        
    Returns:
        positions: Array of positions over time (time_steps, 2)
        velocities: Array of velocities over time (time_steps, 2)
    """
    positions = np.zeros((time_steps, 2))
    velocities = np.zeros((time_steps, 2))
    
    positions[0] = position
    velocities[0] = velocity
    
    for i in range(1, time_steps):
        r = np.linalg.norm(positions[i-1])
        acceleration = -Config.MU * positions[i-1] / (r ** 3)
        
        # Velocity Verlet integration
        positions[i] = positions[i-1] + velocities[i-1] * dt + 0.5 * acceleration * dt**2
        
        r_new = np.linalg.norm(positions[i])
        acceleration_new = -Config.MU * positions[i] / (r_new ** 3)
        
        velocities[i] = velocities[i-1] + 0.5 * (acceleration + acceleration_new) * dt
    
    return positions, velocities


def apply_maneuver(velocity: np.ndarray, delta_v_magnitude: float, 
                   delta_v_angle: float) -> np.ndarray:
    """
    Apply delta-v maneuver to velocity vector
    
    Args:
        velocity: Current velocity [vx, vy] in m/s
        delta_v_magnitude: Magnitude of delta-v in m/s
        delta_v_angle: Angle of delta-v in radians (relative to velocity direction)
                      0 = prograde, π/2 = normal (up), -π/2 = anti-normal (down)
        
    Returns:
        new_velocity: Updated velocity vector
    """
    # Calculate current velocity direction
    v_magnitude = np.linalg.norm(velocity)
    v_angle = np.arctan2(velocity[1], velocity[0])
    
    # Delta-v in absolute inertial frame
    absolute_angle = v_angle + delta_v_angle
    
    # Compute delta-v components
    delta_v_x = delta_v_magnitude * np.cos(absolute_angle)
    delta_v_y = delta_v_magnitude * np.sin(absolute_angle)
    
    # Apply maneuver
    new_velocity = np.array([
        velocity[0] + delta_v_x,
        velocity[1] + delta_v_y
    ])
    
    return new_velocity


def calculate_miss_distance(sat_positions: np.ndarray, 
                           debris_positions: np.ndarray) -> float:
    """
    Calculate minimum distance between satellite and debris
    
    Args:
        sat_positions: Satellite positions over time (N, 2)
        debris_positions: Debris positions over time (N, 2)
        
    Returns:
        Minimum distance in meters
    """
    distances = np.linalg.norm(sat_positions - debris_positions, axis=1)
    return np.min(distances)


def calculate_tca_and_distance(sat_positions: np.ndarray, 
                               debris_positions: np.ndarray) -> Tuple[int, float]:
    """
    Calculate Time of Closest Approach (TCA) and miss distance
    
    Args:
        sat_positions: Satellite positions over time (N, 2)
        debris_positions: Debris positions over time (N, 2)
        
    Returns:
        tca_index: Time step of closest approach
        miss_distance: Minimum distance in meters
    """
    distances = np.linalg.norm(sat_positions - debris_positions, axis=1)
    tca_index = np.argmin(distances)
    miss_distance = distances[tca_index]
    return tca_index, miss_distance


def add_uncertainty_to_debris(positions: np.ndarray, 
                              uncertainty: float = Config.DEBRIS_POSITION_UNCERTAINTY) -> np.ndarray:
    """
    Add Gaussian noise to debris positions to simulate uncertainty
    
    Args:
        positions: Debris positions (N, 2)
        uncertainty: Standard deviation of position uncertainty in meters
        
    Returns:
        Perturbed positions
    """
    noise = np.random.normal(0, uncertainty, positions.shape)
    return positions + noise


def objective_function(miss_distance: float, delta_v: float, 
                       weight_safety: float = Config.WEIGHT_SAFETY,
                       weight_fuel: float = Config.WEIGHT_FUEL) -> float:
    """
    SAFETY-FOCUSED fitness function - prioritizes avoiding collision
    
    Returns fitness in 0-1 range (higher is better)
    """
    # SAFETY SCORE - most important!
    if miss_distance < Config.CRITICAL_THRESHOLD:
        # CRITICAL: Unacceptable, but give some gradient
        safety_score = (miss_distance / Config.CRITICAL_THRESHOLD) * 0.1
    elif miss_distance < Config.COLLISION_THRESHOLD:
        # HIGH RISK: Linear improvement 0.1 to 0.4
        progress = (miss_distance - Config.CRITICAL_THRESHOLD) / (Config.COLLISION_THRESHOLD - Config.CRITICAL_THRESHOLD)
        safety_score = 0.1 + 0.3 * progress
    elif miss_distance < Config.COLLISION_THRESHOLD * 2:
        # SAFE: Linear improvement 0.4 to 0.8
        progress = (miss_distance - Config.COLLISION_THRESHOLD) / Config.COLLISION_THRESHOLD
        safety_score = 0.4 + 0.4 * progress
    else:
        # VERY SAFE: Diminishing returns 0.8 to 1.0
        excess = miss_distance - Config.COLLISION_THRESHOLD * 2
        safety_score = 0.8 + 0.2 * (1.0 - np.exp(-excess / 100.0))
    
    # FUEL SCORE - secondary consideration
    # Linear penalty for fuel usage
    fuel_score = 1.0 - (delta_v / Config.MAX_DELTA_V)
    fuel_score = np.clip(fuel_score, 0.0, 1.0)
    
    # COMBINED FITNESS
    # Heavily weight safety when in danger
    if miss_distance < Config.COLLISION_THRESHOLD:
        # In danger: 98% safety, 2% fuel
        fitness = 0.98 * safety_score + 0.02 * fuel_score
    else:
        # Safe: use configured weights
        fitness = weight_safety * safety_score + weight_fuel * fuel_score
    
    return np.clip(fitness, 0.0, 1.0)


def decode_maneuver(chromosome: np.ndarray) -> Dict[str, float]:
    """
    Decode maneuver parameters from chromosome/particle
    
    Args:
        chromosome: [time_fraction, delta_v_magnitude, delta_v_angle]
            time_fraction: 0-1 (fraction of simulation time)
            delta_v_magnitude: 0-MAX_DELTA_V (m/s)
            delta_v_angle: -pi to pi (radians)
    
    Returns:
        Dictionary with decoded parameters
    """
    return {
        'time_step': int(chromosome[0] * (Config.SIMULATION_DURATION / Config.TIME_STEP - 1)),
        'delta_v_magnitude': chromosome[1],
        'delta_v_angle': chromosome[2]
    }


def ensure_bounds(chromosome: np.ndarray) -> np.ndarray:
    """
    Ensure chromosome values are within bounds
    
    Args:
        chromosome: [time_fraction, delta_v_magnitude, delta_v_angle]
        
    Returns:
        Bounded chromosome
    """
    bounded = chromosome.copy()
    bounded[0] = np.clip(bounded[0], 0.0, 1.0)  # time fraction
    bounded[1] = np.clip(bounded[1], Config.MIN_DELTA_V, Config.MAX_DELTA_V)  # delta-v
    bounded[2] = np.clip(bounded[2], -np.pi, np.pi)  # angle
    return bounded


def save_results(results: Dict, filename: str = "results/optimization_results.txt"):
    """
    Save optimization results to file
    
    Args:
        results: Dictionary containing optimization results
        filename: Output filename
    """
    with open(filename, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("SATELLITE COLLISION AVOIDANCE - OPTIMIZATION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        for key, value in results.items():
            if isinstance(value, dict):
                f.write(f"\n{key}:\n")
                for k, v in value.items():
                    f.write(f"  {k}: {v}\n")
            else:
                f.write(f"{key}: {value}\n")
    
    print(f"Results saved to {filename}")