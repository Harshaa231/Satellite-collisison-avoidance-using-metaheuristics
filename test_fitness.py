"""
Test fitness function to ensure it rewards good solutions
"""

import numpy as np
from utils import objective_function, Config

print("="*70)
print("FITNESS FUNCTION TEST")
print("="*70)

print(f"\nConfiguration:")
print(f"  Critical Threshold: {Config.CRITICAL_THRESHOLD}m")
print(f"  Collision Threshold: {Config.COLLISION_THRESHOLD}m")
print(f"  Max Delta-V: {Config.MAX_DELTA_V} m/s")

print(f"\n{'Miss Distance (m)':<20} {'Delta-V (m/s)':<15} {'Fitness':<10} {'Interpretation'}")
print("-"*70)

# Test various scenarios
test_cases = [
    (20, 0.5, "CRITICAL - min ΔV"),
    (20, 2.0, "CRITICAL - large ΔV"),
    (40, 1.0, "CRITICAL - medium"),
    (75, 1.5, "High Risk - medium ΔV"),
    (100, 1.0, "At threshold - low ΔV"),
    (100, 3.0, "At threshold - high ΔV"),
    (150, 1.5, "SAFE - efficient"),
    (150, 5.0, "SAFE - expensive"),
    (200, 2.0, "Very SAFE - medium ΔV"),
    (300, 1.0, "Extra SAFE - low ΔV"),
]

for miss_dist, delta_v, description in test_cases:
    fitness = objective_function(miss_dist, delta_v)
    print(f"{miss_dist:<20.1f} {delta_v:<15.1f} {fitness:<10.4f} {description}")

print("\n" + "="*70)
print("ANALYSIS")
print("="*70)

# Check if fitness increases with miss distance
print("\nDoes fitness increase with miss distance? (holding ΔV constant)")
dv = 2.0
distances = [30, 60, 100, 150, 200, 250]
fitnesses = [objective_function(d, dv) for d in distances]

print(f"  ΔV = {dv} m/s:")
for d, f in zip(distances, fitnesses):
    print(f"    {d}m → fitness={f:.4f}")

increasing = all(fitnesses[i] < fitnesses[i+1] for i in range(len(fitnesses)-1))
print(f"  ✓ Monotonically increasing: {increasing}")

# Check if fitness decreases with delta-v (at safe distance)
print("\nDoes fitness decrease with ΔV? (holding safe distance constant)")
miss = 180
dvs = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
fitnesses2 = [objective_function(miss, dv) for dv in dvs]

print(f"  Miss Distance = {miss}m:")
for dv, f in zip(dvs, fitnesses2):
    print(f"    ΔV={dv}m/s → fitness={f:.4f}")

decreasing = all(fitnesses2[i] > fitnesses2[i+1] for i in range(len(fitnesses2)-1))
print(f"  ✓ Monotonically decreasing: {decreasing}")

# Find optimal region
print("\nOptimal region search (miss distance 100-300m, ΔV 0.5-5.0m/s):")
best_fitness = 0
best_miss = 0
best_dv = 0

for miss in range(100, 301, 20):
    for dv in np.arange(0.5, 5.1, 0.5):
        fit = objective_function(miss, dv)
        if fit > best_fitness:
            best_fitness = fit
            best_miss = miss
            best_dv = dv

print(f"  Best combination: Miss={best_miss}m, ΔV={best_dv:.1f}m/s → Fitness={best_fitness:.4f}")

print("\n" + "="*70)
print("RECOMMENDATIONS")
print("="*70)

if best_fitness < 0.6:
    print("  WARNING: Best achievable fitness is low (<0.6)")
    print("   This will make optimization difficult")
    print("   Consider adjusting fitness function parameters")
elif best_fitness < 0.8:
    print("✓ Fitness function is reasonable (0.6-0.8 max)")
    print("  Optimization should work but may be slow")
else:
    print("✓ Fitness function looks good (>0.8 achievable)")
    print("  Optimization should converge well")

print(f"\nExpected optimization behavior:")
print(f"  - Algorithm will push toward {best_miss}m miss distance")
print(f"  - Preferred ΔV around {best_dv:.1f} m/s")
print(f"  - Maximum achievable fitness: {best_fitness:.4f}")

print("\n" + "="*70)