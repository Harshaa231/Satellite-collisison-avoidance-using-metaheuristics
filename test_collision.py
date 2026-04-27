"""
Quick test to verify collision scenario is working correctly
Run this BEFORE running main.py to verify setup
"""

import numpy as np
from simulation import CollisionScenario
from utils import Config

print("="*60)
print("COLLISION SCENARIO VERIFICATION TEST")
print("="*60)

# Create scenario
print("\nCreating collision scenario with 2 debris...")
scenario = CollisionScenario(num_debris=2, with_uncertainty=False)

print("\nOrbital parameters:")
print(f"  Satellite velocity: {np.linalg.norm(scenario.satellite.initial_velocity):.1f} m/s")
print(f"  Orbital radius: {Config.ORBITAL_RADIUS/1000:.0f} km")
print(f"  Orbital period: {2*np.pi*Config.ORBITAL_RADIUS/np.linalg.norm(scenario.satellite.initial_velocity)/60:.1f} minutes")

# Check debris setup
print("\nDebris initial conditions:")
for debris in scenario.debris_list:
    debris_vel = np.linalg.norm(debris.initial_velocity)
    sat_vel = np.linalg.norm(scenario.satellite.initial_velocity)
    vel_diff = debris_vel - sat_vel
    
    # Initial separation
    sep = np.linalg.norm(debris.initial_position - scenario.satellite.initial_position)
    
    print(f"\n  {debris.name}:")
    print(f"    Velocity: {debris_vel:.2f} m/s (satellite: {sat_vel:.2f} m/s)")
    print(f"    Velocity difference: {vel_diff:+.2f} m/s")
    print(f"    Initial separation: {sep:.0f} m")
    
    if abs(vel_diff) < 5.0:
        print(f"    ✓ Good: Similar speeds will create close encounter")
    else:
        print(f"    ⚠ WARNING: Large speed difference may prevent collision")

# Propagate orbits
print("\nPropagating orbits...")
scenario.propagate_all()

# Check for collisions
collision_info = scenario.check_collisions()

print("\n" + "="*60)
print("COLLISION ASSESSMENT")
print("="*60)

all_safe = True
for debris_name, miss_distance, tca_index in collision_info:
    tca_time = tca_index * Config.TIME_STEP
    tca_minutes = tca_time / 60
    
    if miss_distance < Config.CRITICAL_THRESHOLD:
        risk = "CRITICAL "
        all_safe = False
    elif miss_distance < Config.COLLISION_THRESHOLD:
        risk = "HIGH "
        all_safe = False
    else:
        risk = "LOW "
    
    print(f"\n{debris_name}:")
    print(f"  Miss Distance: {miss_distance:.1f} meters")
    print(f"  TCA Time: {tca_time:.0f} seconds ({tca_minutes:.1f} minutes)")
    print(f"  TCA Index: {tca_index}")
    print(f"  Risk Level: {risk}")
    
    # Check if timing is good
    if 400 < tca_time < 2400:
        print(f"   Good timing: Maneuver window available")
    elif tca_time < 400:
        print(f"   Too early: Not enough time for maneuver")
    else:
        print(f"   Too late: Outside optimal window")

print("\n" + "="*60)
print("TEST RESULTS")
print("="*60)

if all_safe:
    print(" FAIL: No collision risk detected!")
    print("   Problem: Debris are too far away")
    print("\n   Expected: At least one debris with miss distance < 100m")
    print("   Actual: All debris are safe")
else:
    print(" PASS: Collision risk detected!")
    print("   The scenario is ready for optimization")
    print("\n   You can now run: python main.py")

print("="*60)