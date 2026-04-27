"""
Test if maneuvers actually change the trajectory
Run this to verify maneuver application works
"""

import numpy as np
from simulation import CollisionScenario, SpaceObject
from utils import Config
import matplotlib.pyplot as plt

print("="*70)
print("MANEUVER EFFECTIVENESS TEST")
print("="*70)

# Create scenario
print("\n1. Creating collision scenario...")
scenario = CollisionScenario(num_debris=1, with_uncertainty=False)
scenario.propagate_all()

# Get baseline collision info
collision_info = scenario.check_collisions()
baseline_miss = collision_info[0][1]
baseline_tca = collision_info[0][2]

print(f"\nBaseline (No Maneuver):")
print(f"  Miss Distance: {baseline_miss:.1f} m")
print(f"  TCA: {baseline_tca * Config.TIME_STEP:.0f} seconds")

# Test maneuver 1: Prograde (speed up)
print(f"\n2. Testing Prograde Maneuver (speed up)...")
test_time = max(10, baseline_tca - 20)  # Before TCA
test_dv = 2.0  # m/s
test_angle = 0.0  # prograde

sat_with_maneuver1 = SpaceObject(
    "test_sat", 
    scenario.satellite.initial_position.copy(),
    scenario.satellite.initial_velocity.copy()
)
sat_with_maneuver1.apply_maneuver_at_time(
    test_time, test_dv, test_angle, 
    scenario.time_steps, Config.TIME_STEP
)

# Calculate new miss distance
distances1 = np.linalg.norm(
    sat_with_maneuver1.positions - scenario.debris_list[0].positions, 
    axis=1
)
new_miss1 = np.min(distances1)
new_tca1 = np.argmin(distances1)

print(f"  New Miss Distance: {new_miss1:.1f} m")
print(f"  Change: {new_miss1 - baseline_miss:+.1f} m")
print(f"  New TCA: {new_tca1 * Config.TIME_STEP:.0f} seconds")

# Test maneuver 2: Normal (perpendicular up)
print(f"\n3. Testing Normal Maneuver (perpendicular)...")
test_angle2 = np.pi / 2  # normal direction

sat_with_maneuver2 = SpaceObject(
    "test_sat", 
    scenario.satellite.initial_position.copy(),
    scenario.satellite.initial_velocity.copy()
)
sat_with_maneuver2.apply_maneuver_at_time(
    test_time, test_dv, test_angle2, 
    scenario.time_steps, Config.TIME_STEP
)

distances2 = np.linalg.norm(
    sat_with_maneuver2.positions - scenario.debris_list[0].positions, 
    axis=1
)
new_miss2 = np.min(distances2)
new_tca2 = np.argmin(distances2)

print(f"  New Miss Distance: {new_miss2:.1f} m")
print(f"  Change: {new_miss2 - baseline_miss:+.1f} m")
print(f"  New TCA: {new_tca2 * Config.TIME_STEP:.0f} seconds")

# Test maneuver 3: Anti-normal (perpendicular down)
print(f"\n4. Testing Anti-Normal Maneuver (perpendicular down)...")
test_angle3 = -np.pi / 2

sat_with_maneuver3 = SpaceObject(
    "test_sat", 
    scenario.satellite.initial_position.copy(),
    scenario.satellite.initial_velocity.copy()
)
sat_with_maneuver3.apply_maneuver_at_time(
    test_time, test_dv, test_angle3, 
    scenario.time_steps, Config.TIME_STEP
)

distances3 = np.linalg.norm(
    sat_with_maneuver3.positions - scenario.debris_list[0].positions, 
    axis=1
)
new_miss3 = np.min(distances3)
new_tca3 = np.argmin(distances3)

print(f"  New Miss Distance: {new_miss3:.1f} m")
print(f"  Change: {new_miss3 - baseline_miss:+.1f} m")
print(f"  New TCA: {new_tca3 * Config.TIME_STEP:.0f} seconds")

# Results
print("\n" + "="*70)
print("TEST RESULTS")
print("="*70)

changes = [
    abs(new_miss1 - baseline_miss),
    abs(new_miss2 - baseline_miss),
    abs(new_miss3 - baseline_miss)
]
max_change = max(changes)

if max_change < 5:
    print(" FAIL: Maneuvers have NO EFFECT!")
    print(f"   Maximum change: {max_change:.1f} m")
    print("\n   PROBLEM: Maneuver application is not working")
    print("   FIX: Check simulation.py apply_maneuver_at_time function")
elif max_change < 20:
    print("  WARNING: Maneuvers have SMALL effect")
    print(f"   Maximum change: {max_change:.1f} m")
    print("\n   May need larger delta-v or earlier maneuver time")
else:
    print(" PASS: Maneuvers are EFFECTIVE!")
    print(f"   Maximum change: {max_change:.1f} m")
    print("\n   Maneuver application is working correctly")
    
    # Find best direction
    best_idx = changes.index(max_change)
    directions = ["Prograde", "Normal", "Anti-Normal"]
    print(f"   Best direction: {directions[best_idx]}")

# Plot comparison
print("\n5. Generating comparison plot...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Trajectories
ax1.plot(scenario.satellite.positions[:, 0]/1000, 
         scenario.satellite.positions[:, 1]/1000,
         'b-', label='No Maneuver', linewidth=2)
ax1.plot(sat_with_maneuver1.positions[:, 0]/1000,
         sat_with_maneuver1.positions[:, 1]/1000,
         'g--', label='With Prograde', linewidth=2)
ax1.plot(sat_with_maneuver2.positions[:, 0]/1000,
         sat_with_maneuver2.positions[:, 1]/1000,
         'r--', label='With Normal', linewidth=2)
ax1.plot(scenario.debris_list[0].positions[:, 0]/1000,
         scenario.debris_list[0].positions[:, 1]/1000,
         'k:', label='Debris', linewidth=2)

earth = plt.Circle((0, 0), Config.EARTH_RADIUS/1000, color='lightblue')
ax1.add_patch(earth)
ax1.set_xlabel('X (km)')
ax1.set_ylabel('Y (km)')
ax1.set_title('Orbital Trajectories')
ax1.legend()
ax1.axis('equal')
ax1.grid(True, alpha=0.3)

# Distance over time
time = np.arange(len(distances1)) * Config.TIME_STEP / 60
baseline_dist = np.linalg.norm(
    scenario.satellite.positions - scenario.debris_list[0].positions,
    axis=1
)

ax2.plot(time, baseline_dist, 'b-', label='No Maneuver', linewidth=2)
ax2.plot(time, distances1, 'g--', label='With Prograde', linewidth=2)
ax2.plot(time, distances2, 'r--', label='With Normal', linewidth=2)
ax2.axhline(Config.COLLISION_THRESHOLD, color='orange', linestyle='--',
           label='Collision Threshold')
ax2.set_xlabel('Time (minutes)')
ax2.set_ylabel('Distance (m)')
ax2.set_title('Distance vs Time')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/maneuver_test.png', dpi=150, bbox_inches='tight')
print("   Saved plot to plots/maneuver_test.png")

print("\n" + "="*70)
print("If maneuvers are effective, you can run: python main.py")
print("="*70)