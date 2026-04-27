"""
WORKING SIMULATION - Simple 2D collision scenario that ACTUALLY WORKS
Replace your simulation.py with this file
"""

import numpy as np
from typing import Tuple, List

# Import from utils
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from utils import Config

def orbital_velocity(radius):
    """Calculate orbital velocity"""
    return np.sqrt(Config.MU / radius)


class SpaceObject:
    """Simple space object - satellite or debris"""
    
    def __init__(self, name, position, velocity):
        self.name = name
        self.initial_position = position.copy()
        self.initial_velocity = velocity.copy()
        self.positions = None
        self.velocities = None
        self.maneuver_applied = False
        self.maneuver_time_step = None
        self.maneuver_magnitude = None
        self.maneuver_angle = None
    
    def propagate(self, time_steps, dt):
        """Simple linear propagation (good enough for short timescales)"""
        self.positions = np.zeros((time_steps, 2))
        self.velocities = np.zeros((time_steps, 2))
        
        self.positions[0] = self.initial_position
        self.velocities[0] = self.initial_velocity
        
        for i in range(1, time_steps):
            # Simple linear motion (ignoring gravity for simplicity)
            # For short distances and times, this is acceptable
            self.positions[i] = self.positions[i-1] + self.velocities[i-1] * dt
            self.velocities[i] = self.velocities[i-1]
    
    def apply_maneuver_at_time(self, time_step, delta_v_magnitude, delta_v_angle, 
                               total_time_steps, dt):
        """Apply maneuver and re-propagate"""
        time_step = max(1, min(time_step, total_time_steps - 10))
        
        # Propagate until maneuver
        self.positions = np.zeros((total_time_steps, 2))
        self.velocities = np.zeros((total_time_steps, 2))
        
        self.positions[0] = self.initial_position
        self.velocities[0] = self.initial_velocity
        
        for i in range(1, time_step + 1):
            self.positions[i] = self.positions[i-1] + self.velocities[i-1] * dt
            self.velocities[i] = self.velocities[i-1]
        
        # Apply maneuver
        current_velocity = self.velocities[time_step]
        v_angle = np.arctan2(current_velocity[1], current_velocity[0])
        absolute_angle = v_angle + delta_v_angle
        
        delta_v = np.array([
            delta_v_magnitude * np.cos(absolute_angle),
            delta_v_magnitude * np.sin(absolute_angle)
        ])
        
        new_velocity = current_velocity + delta_v
        
        # Propagate after maneuver
        for i in range(time_step + 1, total_time_steps):
            self.positions[i] = self.positions[i-1] + new_velocity * dt
            self.velocities[i] = new_velocity
        
        # Store maneuver info
        self.maneuver_applied = True
        self.maneuver_time_step = time_step
        self.maneuver_magnitude = delta_v_magnitude
        self.maneuver_angle = delta_v_angle


class CollisionScenario:
    """Simple collision scenario"""
    
    def __init__(self, num_debris=1, with_uncertainty=True):
        self.num_debris = num_debris
        self.with_uncertainty = with_uncertainty
        
        self.time_steps = int(Config.SIMULATION_DURATION / Config.TIME_STEP)
        self.time_array = np.arange(0, Config.SIMULATION_DURATION, Config.TIME_STEP)
        
        self.satellite = None
        self.debris_list = []
        self.initialize_scenario()
    
    def initialize_scenario(self):
        """Create SIMPLE collision scenario in 2D plane"""
        
        # SATELLITE: At origin, moving in +X direction
        sat_position = np.array([0.0, 0.0])
        sat_velocity = np.array([7616.0, 0.0])  # ~orbital velocity
        
        self.satellite = SpaceObject("Satellite", sat_position, sat_velocity)
        
        # DEBRIS 1: Ahead of satellite, moving slightly slower
        # This creates a catch-up collision scenario
        debris1_position = np.array([600.0, 25.0])  # 600m ahead, 25m offset
        debris1_velocity = np.array([7615.2, 0.0])  # 0.8 m/s slower
        
        debris1 = SpaceObject("Debris-1", debris1_position, debris1_velocity)
        self.debris_list.append(debris1)
        
        # DEBRIS 2: Different encounter
        if self.num_debris == 2:
            debris2_position = np.array([-800.0, -30.0])  # Behind, offset
            debris2_velocity = np.array([7617.5, 0.0])  # 1.5 m/s faster
            
            debris2 = SpaceObject("Debris-2", debris2_position, debris2_velocity)
            self.debris_list.append(debris2)
        
        print(f"\nDEBUG: Scenario initialized")
        print(f"  Satellite: pos={sat_position}, vel={sat_velocity}")
        for debris in self.debris_list:
            sep = np.linalg.norm(debris.initial_position - sat_position)
            print(f"  {debris.name}: pos={debris.initial_position}, vel={debris.initial_velocity}")
            print(f"    Initial separation: {sep:.1f} m")
    
    def propagate_all(self):
        """Propagate all objects"""
        self.satellite.propagate(self.time_steps, Config.TIME_STEP)
        for debris in self.debris_list:
            debris.propagate(self.time_steps, Config.TIME_STEP)
    
    def check_collisions(self):
        """Check for collisions"""
        collision_info = []
        
        for debris in self.debris_list:
            distances = np.linalg.norm(self.satellite.positions - debris.positions, axis=1)
            tca_index = np.argmin(distances)
            miss_distance = distances[tca_index]
            
            collision_info.append((debris.name, miss_distance, tca_index))
        
        return collision_info
    
    def evaluate_maneuver(self, time_step, delta_v_magnitude, delta_v_angle, num_samples=1):
        """Evaluate a maneuver"""
        time_step = max(1, min(time_step, self.time_steps - 10))
        
        miss_distances = []
        
        for _ in range(num_samples):
            temp_sat = SpaceObject(
                "temp",
                self.satellite.initial_position.copy(),
                self.satellite.initial_velocity.copy()
            )
            
            temp_sat.apply_maneuver_at_time(
                time_step, delta_v_magnitude, delta_v_angle,
                self.time_steps, Config.TIME_STEP
            )
            
            debris_misses = []
            for debris in self.debris_list:
                if self.with_uncertainty and num_samples > 1:
                    noise = np.random.normal(0, Config.DEBRIS_POSITION_UNCERTAINTY, debris.positions.shape)
                    perturbed = debris.positions + noise
                    dist = np.linalg.norm(temp_sat.positions - perturbed, axis=1)
                else:
                    dist = np.linalg.norm(temp_sat.positions - debris.positions, axis=1)
                
                debris_misses.append(np.min(dist))
            
            miss_distances.append(min(debris_misses))
        
        return np.mean(miss_distances), np.min(miss_distances)
    
    def apply_optimal_maneuver(self, time_step, delta_v_magnitude, delta_v_angle):
        """Apply maneuver to satellite"""
        self.satellite.apply_maneuver_at_time(
            time_step, delta_v_magnitude, delta_v_angle,
            self.time_steps, Config.TIME_STEP
        )
    
    def get_all_miss_distances(self):
        """Get distances over time"""
        all_distances = []
        for debris in self.debris_list:
            distances = np.linalg.norm(self.satellite.positions - debris.positions, axis=1)
            all_distances.append(distances)
        return np.min(np.array(all_distances), axis=0)
    
    def get_scenario_info(self):
        """Get scenario info"""
        collision_info = self.check_collisions()
        
        info = {
            'num_debris': self.num_debris,
            'simulation_duration': Config.SIMULATION_DURATION,
            'time_steps': self.time_steps,
            'collision_threshold': Config.COLLISION_THRESHOLD,
            'debris_info': []
        }
        
        for debris_name, miss_dist, tca_idx in collision_info:
            tca_time = tca_idx * Config.TIME_STEP
            info['debris_info'].append({
                'name': debris_name,
                'miss_distance_no_maneuver': miss_dist,
                'tca_time': tca_time,
                'collision_risk': miss_dist < Config.COLLISION_THRESHOLD
            })
        
        return info