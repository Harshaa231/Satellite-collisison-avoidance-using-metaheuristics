"""
Visualization functions for collision avoidance results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
from utils import Config

# Set publication-quality plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9


def plot_orbits(scenario, save_path: str = "plots/orbits.png", title_suffix: str = ""):
    """
    Plot satellite and debris orbits
    
    Args:
        scenario: CollisionScenario object
        save_path: Path to save figure
        title_suffix: Additional text for title
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Earth
    earth_circle = plt.Circle((0, 0), Config.EARTH_RADIUS/1000, 
                             color='lightblue', label='Earth')
    ax.add_patch(earth_circle)
    
    # Satellite orbit
    sat_x = scenario.satellite.positions[:, 0] / 1000  # Convert to km
    sat_y = scenario.satellite.positions[:, 1] / 1000
    ax.plot(sat_x, sat_y, 'b-', linewidth=2, label='Satellite', alpha=0.7)
    ax.plot(sat_x[0], sat_y[0], 'bo', markersize=10, label='Satellite Start')
    
    # Mark maneuver point if applied
    if hasattr(scenario.satellite, 'maneuver_applied') and scenario.satellite.maneuver_applied:
        maneuver_idx = scenario.satellite.maneuver_time_step
        ax.plot(sat_x[maneuver_idx], sat_y[maneuver_idx], 'g*', markersize=20, 
               markeredgecolor='black', markeredgewidth=1.5, 
               label=f'Maneuver Point (t={maneuver_idx*Config.TIME_STEP:.0f}s)', zorder=10)
        
        # Draw velocity change vector
        dv_mag = scenario.satellite.maneuver_magnitude
        dv_angle = scenario.satellite.maneuver_angle
        
        # Get velocity direction at maneuver point
        vel = scenario.satellite.velocities[maneuver_idx]
        vel_angle = np.arctan2(vel[1], vel[0])
        
        # Delta-v in absolute coordinates (scaled for visualization)
        scale = 50  # km scale for arrow
        dv_abs_angle = vel_angle + dv_angle
        dx = scale * np.cos(dv_abs_angle)
        dy = scale * np.sin(dv_abs_angle)
        
        ax.arrow(sat_x[maneuver_idx], sat_y[maneuver_idx], dx, dy,
                head_width=30, head_length=20, fc='green', ec='darkgreen',
                linewidth=2, alpha=0.7, zorder=9)
        ax.text(sat_x[maneuver_idx] + dx*0.5, sat_y[maneuver_idx] + dy*0.5,
               f'ΔV={dv_mag:.2f}m/s', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # Debris orbits
    colors = ['red', 'orange']
    for i, debris in enumerate(scenario.debris_list):
        debris_x = debris.positions[:, 0] / 1000
        debris_y = debris.positions[:, 1] / 1000
        ax.plot(debris_x, debris_y, color=colors[i], linestyle='--', 
               linewidth=2, label=debris.name, alpha=0.7)
        ax.plot(debris_x[0], debris_y[0], 'o', color=colors[i], 
               markersize=10, label=f'{debris.name} Start')
    
    # Mark closest approach points
    for debris in scenario.debris_list:
        distances = np.linalg.norm(scenario.satellite.positions - debris.positions, axis=1)
        tca_idx = np.argmin(distances)
        min_dist = distances[tca_idx]
        
        ax.plot(sat_x[tca_idx], sat_y[tca_idx], 'g*' if min_dist > Config.COLLISION_THRESHOLD else 'r*', 
               markersize=15, markeredgecolor='black', markeredgewidth=0.5)
        ax.plot(debris.positions[tca_idx, 0]/1000, 
               debris.positions[tca_idx, 1]/1000, 'r*', 
               markersize=15, markeredgecolor='black', markeredgewidth=0.5)
        
        # Draw line connecting closest approach
        ax.plot([sat_x[tca_idx], debris.positions[tca_idx, 0]/1000],
               [sat_y[tca_idx], debris.positions[tca_idx, 1]/1000],
               'k--', linewidth=1, alpha=0.5)
        
        # Annotate miss distance
        mid_x = (sat_x[tca_idx] + debris.positions[tca_idx, 0]/1000) / 2
        mid_y = (sat_y[tca_idx] + debris.positions[tca_idx, 1]/1000) / 2
        ax.text(mid_x, mid_y, f'{min_dist:.0f}m', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('X Position (km)', fontweight='bold')
    ax.set_ylabel('Y Position (km)', fontweight='bold')
    ax.set_title(f'Satellite and Debris Orbits {title_suffix}', fontweight='bold', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=200)
    print(f"Saved orbit plot to {save_path}")
    plt.close()


def plot_distance_vs_time(scenario, save_path: str = "plots/distance_vs_time.png", 
                         title_suffix: str = ""):
    """
    Plot distance between satellite and debris over time
    
    Args:
        scenario: CollisionScenario object
        save_path: Path to save figure
        title_suffix: Additional text for title
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    time_minutes = scenario.time_array / 60  # Convert to minutes
    
    # Plot distance for each debris
    colors = ['red', 'orange']
    for i, debris in enumerate(scenario.debris_list):
        distances = np.linalg.norm(
            scenario.satellite.positions - debris.positions, axis=1
        )
        ax.plot(time_minutes, distances, color=colors[i], linewidth=2, 
               label=f'Distance to {debris.name}')
        
        # Mark TCA
        tca_idx = np.argmin(distances)
        ax.plot(time_minutes[tca_idx], distances[tca_idx], 'o', 
               color=colors[i], markersize=10, 
               label=f'TCA: {distances[tca_idx]:.1f} m')
    
    # Threshold lines
    ax.axhline(y=Config.COLLISION_THRESHOLD, color='orange', linestyle='--', 
              linewidth=2, label=f'Collision Threshold ({Config.COLLISION_THRESHOLD} m)')
    ax.axhline(y=Config.CRITICAL_THRESHOLD, color='red', linestyle='--', 
              linewidth=2, label=f'Critical Threshold ({Config.CRITICAL_THRESHOLD} m)')
    
    ax.set_xlabel('Time (minutes)', fontweight='bold')
    ax.set_ylabel('Distance (m)', fontweight='bold')
    ax.set_title(f'Satellite-Debris Distance Over Time {title_suffix}', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Saved distance plot to {save_path}")
    plt.close()


def plot_convergence(ga_results: Dict, pso_results: Dict, 
                    save_path: str = "plots/convergence.png"):
    """
    Plot convergence comparison between GA and PSO
    
    Args:
        ga_results: GA optimization results
        pso_results: PSO optimization results
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Best fitness evolution
    ga_generations = range(len(ga_results['fitness_history']))
    pso_iterations = range(len(pso_results['fitness_history']))
    
    ax1.plot(ga_generations, ga_results['fitness_history'], 'b-', 
            linewidth=2, label='GA Best Fitness')
    ax1.plot(pso_iterations, pso_results['fitness_history'], 'r-', 
            linewidth=2, label='PSO Best Fitness')
    ax1.set_xlabel('Generation / Iteration', fontweight='bold')
    ax1.set_ylabel('Best Fitness', fontweight='bold')
    ax1.set_title('Best Fitness Convergence', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Average fitness evolution
    ax2.plot(ga_generations, ga_results['avg_fitness_history'], 'b--', 
            linewidth=2, label='GA Average Fitness')
    ax2.plot(pso_iterations, pso_results['avg_fitness_history'], 'r--', 
            linewidth=2, label='PSO Average Fitness')
    ax2.set_xlabel('Generation / Iteration', fontweight='bold')
    ax2.set_ylabel('Average Fitness', fontweight='bold')
    ax2.set_title('Average Population Fitness', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Saved convergence plot to {save_path}")
    plt.close()


def plot_pareto_front(delta_v_values: List[float], miss_distances: List[float],
                     save_path: str = "plots/pareto_front.png"):
    """
    Plot Pareto front showing fuel-safety trade-off
    
    Args:
        delta_v_values: List of delta-v magnitudes
        miss_distances: List of corresponding miss distances
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Sort points for better visualization
    sorted_indices = np.argsort(delta_v_values)
    delta_v_sorted = np.array(delta_v_values)[sorted_indices]
    miss_dist_sorted = np.array(miss_distances)[sorted_indices]
    
    # Plot Pareto front
    ax.plot(delta_v_sorted, miss_dist_sorted, 'bo-', linewidth=2, 
           markersize=8, label='Pareto Front')
    
    # Highlight extreme points
    min_fuel_idx = np.argmin(delta_v_sorted)
    max_safety_idx = np.argmax(miss_dist_sorted)
    
    ax.plot(delta_v_sorted[min_fuel_idx], miss_dist_sorted[min_fuel_idx], 
           'gs', markersize=15, label='Min Fuel Solution')
    ax.plot(delta_v_sorted[max_safety_idx], miss_dist_sorted[max_safety_idx], 
           'r^', markersize=15, label='Max Safety Solution')
    
    # Add threshold line
    ax.axhline(y=Config.COLLISION_THRESHOLD, color='orange', linestyle='--', 
              linewidth=2, label=f'Safety Threshold ({Config.COLLISION_THRESHOLD} m)')
    
    ax.set_xlabel('Delta-V (m/s) - Fuel Cost', fontweight='bold')
    ax.set_ylabel('Miss Distance (m) - Safety', fontweight='bold')
    ax.set_title('Pareto Front: Fuel Efficiency vs Safety Trade-off', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Saved Pareto front to {save_path}")
    plt.close()


def plot_comparison_table(ga_results: Dict, pso_results: Dict,
                         save_path: str = "plots/comparison_table.png"):
    """
    Create comparison table between GA and PSO
    
    Args:
        ga_results: GA optimization results
        pso_results: PSO optimization results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare data
    metrics = [
        'Algorithm',
        'Best Fitness',
        'Delta-V (m/s)',
        'Maneuver Time (s)',
        'Maneuver Angle (°)',
        'Avg Miss Distance (m)',
        'Worst Miss Distance (m)',
        'Collision Risk'
    ]
    
    ga_data = [
        'Genetic Algorithm',
        f"{ga_results['best_fitness']:.4f}",
        f"{ga_results['best_maneuver']['delta_v_magnitude']:.3f}",
        f"{ga_results['best_maneuver']['time_step'] * Config.TIME_STEP:.0f}",
        f"{np.rad2deg(ga_results['best_maneuver']['delta_v_angle']):.1f}",
        f"{ga_results['avg_miss_distance']:.1f}",
        f"{ga_results['worst_miss_distance']:.1f}",
        'LOW' if ga_results['avg_miss_distance'] > Config.COLLISION_THRESHOLD else 'HIGH'
    ]
    
    pso_data = [
        'PSO',
        f"{pso_results['best_fitness']:.4f}",
        f"{pso_results['best_maneuver']['delta_v_magnitude']:.3f}",
        f"{pso_results['best_maneuver']['time_step'] * Config.TIME_STEP:.0f}",
        f"{np.rad2deg(pso_results['best_maneuver']['delta_v_angle']):.1f}",
        f"{pso_results['avg_miss_distance']:.1f}",
        f"{pso_results['worst_miss_distance']:.1f}",
        'LOW' if pso_results['avg_miss_distance'] > Config.COLLISION_THRESHOLD else 'HIGH'
    ]
    
    table_data = list(zip(metrics, ga_data, pso_data))
    
    table = ax.table(cellText=table_data, 
                    colLabels=['Metric', 'GA Result', 'PSO Result'],
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.35, 0.325, 0.325])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style cells
    for i in range(1, len(table_data) + 1):
        for j in range(3):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.title('GA vs PSO Performance Comparison', fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Saved comparison table to {save_path}")
    plt.close()


def create_summary_visualization(scenario_before, scenario_after, 
                                ga_results: Dict, pso_results: Dict,
                                save_path: str = "plots/summary.png"):
    """
    Create comprehensive summary visualization
    
    Args:
        scenario_before: Scenario before maneuver
        scenario_after: Scenario after maneuver
        ga_results: GA optimization results
        pso_results: PSO optimization results
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Orbit before maneuver
    ax1 = fig.add_subplot(gs[0, 0])
    plot_orbit_subplot(ax1, scenario_before, "Before Maneuver")
    
    # 2. Orbit after maneuver
    ax2 = fig.add_subplot(gs[0, 1])
    plot_orbit_subplot(ax2, scenario_after, "After Maneuver")
    
    # 3. Distance comparison
    ax3 = fig.add_subplot(gs[0, 2])
    plot_distance_subplot(ax3, scenario_before, scenario_after)
    
    # 4. GA convergence
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(ga_results['fitness_history'], 'b-', linewidth=2)
    ax4.set_title('GA Convergence', fontweight='bold')
    ax4.set_xlabel('Generation')
    ax4.set_ylabel('Best Fitness')
    ax4.grid(True, alpha=0.3)
    
    # 5. PSO convergence
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(pso_results['fitness_history'], 'r-', linewidth=2)
    ax5.set_title('PSO Convergence', fontweight='bold')
    ax5.set_xlabel('Iteration')
    ax5.set_ylabel('Best Fitness')
    ax5.grid(True, alpha=0.3)
    
    # 6. Comparison
    ax6 = fig.add_subplot(gs[1, 2])
    plot_bar_comparison(ax6, ga_results, pso_results)
    
    # 7-9. Text summary
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    create_text_summary(ax7, ga_results, pso_results)
    
    plt.suptitle('Satellite Collision Avoidance - Comprehensive Results', 
                fontsize=16, fontweight='bold')
    plt.savefig(save_path, bbox_inches='tight', dpi=200)
    print(f"Saved summary visualization to {save_path}")
    plt.close()


def plot_orbit_subplot(ax, scenario, title):
    """Helper function to plot orbit in subplot"""
    earth_circle = plt.Circle((0, 0), Config.EARTH_RADIUS/1000, color='lightblue')
    ax.add_patch(earth_circle)
    
    sat_x = scenario.satellite.positions[:, 0] / 1000
    sat_y = scenario.satellite.positions[:, 1] / 1000
    ax.plot(sat_x, sat_y, 'b-', linewidth=1.5, label='Satellite')
    
    for debris in scenario.debris_list:
        debris_x = debris.positions[:, 0] / 1000
        debris_y = debris.positions[:, 1] / 1000
        ax.plot(debris_x, debris_y, 'r--', linewidth=1.5, label='Debris')
    
    ax.set_title(title, fontweight='bold')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)


def plot_distance_subplot(ax, scenario_before, scenario_after):
    """Helper function to plot distance comparison"""
    time_min = scenario_before.time_array / 60
    
    dist_before = scenario_before.get_all_miss_distances()
    dist_after = scenario_after.get_all_miss_distances()
    
    ax.plot(time_min, dist_before, 'r-', linewidth=2, label='Before Maneuver')
    ax.plot(time_min, dist_after, 'g-', linewidth=2, label='After Maneuver')
    ax.axhline(Config.COLLISION_THRESHOLD, color='orange', linestyle='--', label='Threshold')
    
    ax.set_title('Distance Over Time', fontweight='bold')
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Distance (m)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_bar_comparison(ax, ga_results, pso_results):
    """Helper function to plot bar comparison"""
    metrics = ['Fitness', 'Miss Dist.\n(÷100)', 'Delta-V']
    ga_values = [
        ga_results['best_fitness'],
        ga_results['avg_miss_distance'] / 100,
        ga_results['best_maneuver']['delta_v_magnitude']
    ]
    pso_values = [
        pso_results['best_fitness'],
        pso_results['avg_miss_distance'] / 100,
        pso_results['best_maneuver']['delta_v_magnitude']
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    ax.bar(x - width/2, ga_values, width, label='GA', color='blue', alpha=0.7)
    ax.bar(x + width/2, pso_values, width, label='PSO', color='red', alpha=0.7)
    
    ax.set_title('Performance Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')


def create_text_summary(ax, ga_results, pso_results):
    """Helper function to create text summary"""
    summary_text = f"""
    OPTIMIZATION SUMMARY
    
    Genetic Algorithm:
    • Best Fitness: {ga_results['best_fitness']:.4f}
    • Delta-V: {ga_results['best_maneuver']['delta_v_magnitude']:.3f} m/s
    • Maneuver Time: {ga_results['best_maneuver']['time_step'] * Config.TIME_STEP:.0f} seconds
    • Average Miss Distance: {ga_results['avg_miss_distance']:.1f} m
    • Worst-case Miss Distance: {ga_results['worst_miss_distance']:.1f} m
    
    Particle Swarm Optimization:
    • Best Fitness: {pso_results['best_fitness']:.4f}
    • Delta-V: {pso_results['best_maneuver']['delta_v_magnitude']:.3f} m/s
    • Maneuver Time: {pso_results['best_maneuver']['time_step'] * Config.TIME_STEP:.0f} seconds
    • Average Miss Distance: {pso_results['avg_miss_distance']:.1f} m
    • Worst-case Miss Distance: {pso_results['worst_miss_distance']:.1f} m
    """
    
    ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))