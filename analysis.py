"""
Statistical analysis and performance metrics for publication
"""

import numpy as np
from typing import Dict, List, Tuple
from utils import Config
import matplotlib.pyplot as plt
import seaborn as sns


def monte_carlo_analysis(scenario, maneuver_params: Dict, 
                         num_samples: int = 50) -> Dict:
    """
    Perform Monte Carlo analysis to assess maneuver robustness under uncertainty
    
    Args:
        scenario: CollisionScenario object
        maneuver_params: Dictionary with maneuver parameters
        num_samples: Number of Monte Carlo samples
        
    Returns:
        Dictionary with statistical results
    """
    print("\n" + "="*60)
    print("MONTE CARLO ROBUSTNESS ANALYSIS")
    print("="*60)
    print(f"Running {num_samples} simulations with position uncertainty...")
    
    miss_distances = []
    collision_count = 0
    critical_count = 0
    
    for i in range(num_samples):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{num_samples} samples...")
        
        avg_miss, worst_miss = scenario.evaluate_maneuver(
            maneuver_params['time_step'],
            maneuver_params['delta_v_magnitude'],
            maneuver_params['delta_v_angle'],
            num_samples=1  # Single sample per iteration
        )
        
        miss_distances.append(avg_miss)
        
        if avg_miss < Config.CRITICAL_THRESHOLD:
            critical_count += 1
        if avg_miss < Config.COLLISION_THRESHOLD:
            collision_count += 1
    
    miss_distances = np.array(miss_distances)
    
    results = {
        'mean_miss_distance': np.mean(miss_distances),
        'std_miss_distance': np.std(miss_distances),
        'min_miss_distance': np.min(miss_distances),
        'max_miss_distance': np.max(miss_distances),
        'median_miss_distance': np.median(miss_distances),
        'percentile_5': np.percentile(miss_distances, 5),
        'percentile_95': np.percentile(miss_distances, 95),
        'collision_probability': collision_count / num_samples,
        'critical_probability': critical_count / num_samples,
        'success_rate': 1.0 - (collision_count / num_samples),
        'all_distances': miss_distances
    }
    
    print(f"\n✓ Monte Carlo Analysis Complete!")
    print(f"  Mean Miss Distance: {results['mean_miss_distance']:.2f} ± {results['std_miss_distance']:.2f} m")
    print(f"  Range: [{results['min_miss_distance']:.2f} - {results['max_miss_distance']:.2f}] m")
    print(f"  Collision Probability: {results['collision_probability']*100:.2f}%")
    print(f"  Success Rate: {results['success_rate']*100:.2f}%")
    
    return results


def calculate_performance_metrics(ga_results: Dict, pso_results: Dict, 
                                  baseline_miss_distance: float) -> Dict:
    """
    Calculate comprehensive performance metrics for comparison
    
    Args:
        ga_results: GA optimization results
        pso_results: PSO optimization results
        baseline_miss_distance: Miss distance without maneuver
        
    Returns:
        Dictionary with performance metrics
    """
    metrics = {
        'ga_improvement': ga_results['avg_miss_distance'] - baseline_miss_distance,
        'pso_improvement': pso_results['avg_miss_distance'] - baseline_miss_distance,
        'ga_improvement_percent': ((ga_results['avg_miss_distance'] - baseline_miss_distance) / 
                                  baseline_miss_distance * 100),
        'pso_improvement_percent': ((pso_results['avg_miss_distance'] - baseline_miss_distance) / 
                                   baseline_miss_distance * 100),
        'ga_fuel_efficiency': ga_results['avg_miss_distance'] / ga_results['best_maneuver']['delta_v_magnitude'],
        'pso_fuel_efficiency': pso_results['avg_miss_distance'] / pso_results['best_maneuver']['delta_v_magnitude'],
        'convergence_speed_ga': len(ga_results['fitness_history']),
        'convergence_speed_pso': len(pso_results['fitness_history']),
        'fitness_improvement_ga': ga_results['best_fitness'] - ga_results['fitness_history'][0],
        'fitness_improvement_pso': pso_results['best_fitness'] - pso_results['fitness_history'][0],
    }
    
    # Determine winner
    if ga_results['best_fitness'] > pso_results['best_fitness']:
        metrics['best_algorithm'] = 'Genetic Algorithm'
        metrics['fitness_advantage'] = ga_results['best_fitness'] - pso_results['best_fitness']
    else:
        metrics['best_algorithm'] = 'Particle Swarm Optimization'
        metrics['fitness_advantage'] = pso_results['best_fitness'] - ga_results['best_fitness']
    
    return metrics


def plot_uncertainty_distribution(mc_results: Dict, algorithm_name: str,
                                  save_path: str = "plots/uncertainty_distribution.png"):
    """
    Plot uncertainty distribution from Monte Carlo analysis
    
    Args:
        mc_results: Monte Carlo analysis results
        algorithm_name: Name of algorithm
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    distances = mc_results['all_distances']
    
    # Histogram with KDE
    ax1.hist(distances, bins=30, density=True, alpha=0.7, color='skyblue', edgecolor='black')
    
    # Add KDE
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(distances)
    x_range = np.linspace(distances.min(), distances.max(), 200)
    ax1.plot(x_range, kde(x_range), 'r-', linewidth=2, label='Kernel Density')
    
    # Add threshold lines
    ax1.axvline(Config.COLLISION_THRESHOLD, color='orange', linestyle='--', 
               linewidth=2, label=f'Collision Threshold ({Config.COLLISION_THRESHOLD}m)')
    ax1.axvline(Config.CRITICAL_THRESHOLD, color='red', linestyle='--', 
               linewidth=2, label=f'Critical Threshold ({Config.CRITICAL_THRESHOLD}m)')
    ax1.axvline(mc_results['mean_miss_distance'], color='green', linestyle='-', 
               linewidth=2, label=f'Mean ({mc_results["mean_miss_distance"]:.1f}m)')
    
    ax1.set_xlabel('Miss Distance (m)', fontweight='bold')
    ax1.set_ylabel('Probability Density', fontweight='bold')
    ax1.set_title(f'Miss Distance Distribution - {algorithm_name}', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    box = ax2.boxplot([distances], vert=True, patch_artist=True,
                      labels=['Miss Distance'])
    box['boxes'][0].set_facecolor('lightblue')
    
    # Add threshold lines
    ax2.axhline(Config.COLLISION_THRESHOLD, color='orange', linestyle='--', 
               linewidth=2, label='Collision Threshold')
    ax2.axhline(Config.CRITICAL_THRESHOLD, color='red', linestyle='--', 
               linewidth=2, label='Critical Threshold')
    
    ax2.set_ylabel('Miss Distance (m)', fontweight='bold')
    ax2.set_title('Statistical Summary', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add statistics text
    stats_text = f"Mean: {mc_results['mean_miss_distance']:.1f}m\n"
    stats_text += f"Std: {mc_results['std_miss_distance']:.1f}m\n"
    stats_text += f"5th: {mc_results['percentile_5']:.1f}m\n"
    stats_text += f"95th: {mc_results['percentile_95']:.1f}m\n"
    stats_text += f"Success: {mc_results['success_rate']*100:.1f}%"
    
    ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=10, fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=200)
    print(f"Saved uncertainty distribution to {save_path}")
    plt.close()


def plot_performance_radar(metrics: Dict, save_path: str = "plots/performance_radar.png"):
    """
    Create radar chart comparing GA and PSO performance
    
    Args:
        metrics: Performance metrics dictionary
        save_path: Path to save figure
    """
    # This is a placeholder - radar charts require more complex setup
    # For publication, you can create this manually or use additional libraries
    print(f"Performance metrics calculated. Consider adding radar chart visualization.")


def generate_latex_table(ga_results: Dict, pso_results: Dict, 
                         metrics: Dict, baseline_miss: float) -> str:
    """
    Generate LaTeX table code for paper
    
    Args:
        ga_results: GA results
        pso_results: PSO results
        metrics: Performance metrics
        baseline_miss: Baseline miss distance
        
    Returns:
        LaTeX table code as string
    """
    latex_code = r"""\begin{table}[h]
\centering
\caption{Comparison of Genetic Algorithm and Particle Swarm Optimization Performance}
\label{tab:comparison}
\begin{tabular}{lcc}
\hline
\textbf{Metric} & \textbf{GA} & \textbf{PSO} \\
\hline
Best Fitness & %.4f & %.4f \\
Delta-V (m/s) & %.3f & %.3f \\
Miss Distance (m) & %.1f & %.1f \\
Improvement over Baseline (\%%) & %.1f & %.1f \\
Fuel Efficiency (m/s per m/s) & %.2f & %.2f \\
Computation Time (s) & %.2f & %.2f \\
\hline
\end{tabular}
\end{table}
""" % (
        ga_results['best_fitness'],
        pso_results['best_fitness'],
        ga_results['best_maneuver']['delta_v_magnitude'],
        pso_results['best_maneuver']['delta_v_magnitude'],
        ga_results['avg_miss_distance'],
        pso_results['avg_miss_distance'],
        metrics['ga_improvement_percent'],
        metrics['pso_improvement_percent'],
        metrics['ga_fuel_efficiency'],
        metrics['pso_fuel_efficiency'],
        ga_results['computation_time'],
        pso_results['computation_time']
    )
    
    return latex_code