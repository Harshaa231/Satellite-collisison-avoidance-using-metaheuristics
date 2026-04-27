def save_comprehensive_results(scenario_info, ga_results, pso_results, collision_info_before):
    """
    Save comprehensive results for the scenario, GA, and PSO analyses.
    Includes baseline collision info, optimization results, and performance metrics.
    """
    pass  # (add your implementation here)


import numpy as np
import time
from datetime import datetime
from simulation import CollisionScenario
from optimization import GeneticAlgorithm, ParticleSwarmOptimization, generate_pareto_front
from visualization import (
    plot_orbits,
    plot_distance_vs_time,
    plot_convergence,
    plot_pareto_front,
    plot_comparison_table,
    create_summary_visualization
)
from analysis import (
    monte_carlo_analysis,
    calculate_performance_metrics,
    plot_uncertainty_distribution,
    generate_latex_table
)
from utils import Config, save_results


def print_header():
    """Print project header"""
    print(" " * 15 + "SATELLITE COLLISION AVOIDANCE USING")
    print(" " * 10 + "METAHEURISTIC OPTIMIZATION UNDER UNCERTAINTY")
    print("-" * 80)
    print(f"\nProject Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Configuration:")
    print(f"  • Simulation Duration: {Config.SIMULATION_DURATION / 60:.1f} minutes")
    print(f"  • Collision Threshold: {Config.COLLISION_THRESHOLD} meters")
    print(f"  • Uncertainty Samples: {Config.NUM_UNCERTAINTY_SAMPLES}")
    print(f"  • GA Population: {Config.GA_POPULATION_SIZE}, Generations: {Config.GA_GENERATIONS}")
    print(f"  • PSO Particles: {Config.PSO_POPULATION_SIZE}, Iterations: {Config.PSO_ITERATIONS}")
    print("-" * 80 + "\n")

def analyze_baseline_scenario(scenario):
    """Analyze scenario without maneuvers"""
    print("\n" )
    print("BASELINE SCENARIO ANALYSIS (No Maneuver)")
    print("-" * 80)

    scenario.propagate_all()
    collision_info = scenario.check_collisions()

    print("\nSimulation Parameters:")
    print(f"  • Number of Debris Objects: {scenario.num_debris}")
    print(f"  • Time Steps: {scenario.time_steps}")
    print(f"  • Time Step Size: {Config.TIME_STEP} seconds")

    print("\nCollision Risk Assessment:")
    for debris_name, miss_distance, tca_index in collision_info:
        tca_time = tca_index * Config.TIME_STEP
        if miss_distance < Config.CRITICAL_THRESHOLD:
            risk_level = "CRITICAL"
        elif miss_distance < Config.COLLISION_THRESHOLD:
            risk_level = "HIGH"
        else:
            risk_level = "LOW"

        print(f"\n  {debris_name}:")
        print(f"    - Miss Distance: {miss_distance:.2f} meters")
        print(f"    - Time of Closest Approach: {tca_time:.0f} seconds ({tca_time / 60:.2f} minutes)")
        print(f"    - Risk Level: {risk_level}")

    return collision_info



def run_optimization(scenario, algorithm_name="both"):
    """
    Run optimization with selected algorithm(s)
    
    Args:
        scenario: CollisionScenario object
        algorithm_name: "ga", "pso", or "both"
    
    Returns:
        Dictionary with results
    """
    results = {}
    
    if algorithm_name in ["ga", "both"]:
        print("\n" + "-"*80)
        print("Running Genetic Algorithm Optimization...")
        print("-"*80)
        start_time = time.time()
        
        ga = GeneticAlgorithm(scenario)
        ga_results = ga.optimize()
        
        ga_time = time.time() - start_time
        ga_results['computation_time'] = ga_time
        results['ga'] = ga_results
        
        print(f"\nGA Computation Time: {ga_time:.2f} seconds")
    
    if algorithm_name in ["pso", "both"]:
        print("\n" + "-"*80)
        print("Running Particle Swarm Optimization...")
        print("-"*80)
        start_time = time.time()
        
        pso = ParticleSwarmOptimization(scenario)
        pso_results = pso.optimize()
        
        pso_time = time.time() - start_time
        pso_results['computation_time'] = pso_time
        results['pso'] = pso_results
        
        print(f"\nPSO Computation Time: {pso_time:.2f} seconds")
    
    return results


def apply_and_evaluate_maneuver(scenario, maneuver_params, algorithm_name):
    """Apply best maneuver and create new scenario"""
    print(f"\n{'-'*80}")
    print(f"APPLYING {algorithm_name} OPTIMAL MANEUVER")
    print("-"*80)
    
    # Create NEW scenario with SAME initial conditions but WITH maneuver
    scenario_with_maneuver = CollisionScenario(
        num_debris=scenario.num_debris, 
        with_uncertainty=False  # Disable uncertainty for visualization
    )
    
    # Important: Use the SAME debris as baseline for fair comparison
    # Copy debris initial conditions
    scenario_with_maneuver.debris_list = []
    for debris in scenario.debris_list:
        from simulation import SpaceObject
        new_debris = SpaceObject(
            debris.name,
            debris.initial_position.copy(),
            debris.initial_velocity.copy()
        )
        new_debris.propagate(scenario_with_maneuver.time_steps, Config.TIME_STEP)
        scenario_with_maneuver.debris_list.append(new_debris)
    
    # Apply maneuver to satellite (this creates different trajectory)
    scenario_with_maneuver.satellite.apply_maneuver_at_time(
        maneuver_params['time_step'],
        maneuver_params['delta_v_magnitude'],
        maneuver_params['delta_v_angle'],
        scenario_with_maneuver.time_steps,
        Config.TIME_STEP
    )
    
    # Evaluate results
    collision_info_after = scenario_with_maneuver.check_collisions()
    
    print(f"\nManeuver Applied:")
    print(f"  • Time: {maneuver_params['time_step'] * Config.TIME_STEP:.0f} seconds ({maneuver_params['time_step'] * Config.TIME_STEP/60:.1f} minutes)")
    print(f"  • Delta-V Magnitude: {maneuver_params['delta_v_magnitude']:.3f} m/s")
    print(f"  • Delta-V Angle: {np.rad2deg(maneuver_params['delta_v_angle']):.1f} degrees")
    
    print(f"\nPost-Maneuver Collision Assessment:")
    for debris_name, miss_distance, tca_index in collision_info_after:
        tca_time = tca_index * Config.TIME_STEP
        risk_level = "CRITICAL" if miss_distance < Config.CRITICAL_THRESHOLD else \
                     "HIGH" if miss_distance < Config.COLLISION_THRESHOLD else "LOW"
        
        print(f"\n  {debris_name}:")
        print(f"    - New Miss Distance: {miss_distance:.2f} meters")
        print(f"    - Time of Closest Approach: {tca_time:.0f} seconds ({tca_time/60:.1f} minutes)")
        print(f"    - Risk Level: {risk_level}")
    
    return scenario_with_maneuver


def generate_all_visualizations(scenario_before, scenario_after_ga, scenario_after_pso,
                                ga_results, pso_results, mc_ga, mc_pso, generate_pareto=False):
    """Generate all visualization plots"""
    print("\n" + "-"*80)
    print("GENERATING PUBLICATION-QUALITY VISUALIZATIONS")
    print("-"*80)
    
    # 1. Orbit plots
    print("\n Creating orbit plots")
    plot_orbits(scenario_before, "plots/orbit_before_maneuver.png", "(Before Maneuver)")
    plot_orbits(scenario_after_ga, "plots/orbit_after_ga.png", "(After GA Maneuver)")
    plot_orbits(scenario_after_pso, "plots/orbit_after_pso.png", "(After PSO Maneuver)")
    
    # 2. Distance plots
    print("Creating distance vs time plots")
    plot_distance_vs_time(scenario_before, "plots/distance_before.png", "(Before Maneuver)")
    plot_distance_vs_time(scenario_after_ga, "plots/distance_after_ga.png", "(After GA)")
    plot_distance_vs_time(scenario_after_pso, "plots/distance_after_pso.png", "(After PSO)")
    
    # 3. Convergence comparison
    print("Creating convergence plots")
    plot_convergence(ga_results, pso_results, "plots/convergence_comparison.png")
    
    # 4. Comparison table
    print("Creating comparison table")
    plot_comparison_table(ga_results, pso_results, "plots/comparison_table.png")
    
    # 5. Summary visualization
    print("Creating comprehensive summary")
    create_summary_visualization(scenario_before, scenario_after_ga, ga_results, pso_results,
                                "plots/comprehensive_summary.png")
    
    # 6. Uncertainty distributions
    print("Creating uncertainty distribution plots")
    plot_uncertainty_distribution(mc_ga, "Genetic Algorithm", "plots/uncertainty_ga.png")
    plot_uncertainty_distribution(mc_pso, "Particle Swarm Optimization", "plots/uncertainty_pso.png")
    
    # 7. Pareto front
    if generate_pareto:
        print("Generating Pareto front")
        scenario_pareto = CollisionScenario(num_debris=1, with_uncertainty=True)
        scenario_pareto.propagate_all()
        pareto_dv, pareto_miss = generate_pareto_front(scenario_pareto, num_points=25)
        plot_pareto_front(pareto_dv, pareto_miss, "plots/pareto_front.png")
    else:
        print("Skipping Pareto front generation")
    


def save_comprehensive_results(scenario_info, ga_results, pso_results, collision_info_before,
                              metrics, mc_ga, mc_pso):
    """Save all results to text file"""
    print("\n" + "-"*80)
    print("SAVING RESULTS")
    print("-"*80)
    
    results = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'scenario_info': scenario_info,
        'baseline_collision_info': collision_info_before,
        'ga_results': {
            'best_fitness': ga_results['best_fitness'],
            'delta_v': ga_results['best_maneuver']['delta_v_magnitude'],
            'maneuver_time': ga_results['best_maneuver']['time_step'] * Config.TIME_STEP,
            'maneuver_angle_deg': np.rad2deg(ga_results['best_maneuver']['delta_v_angle']),
            'avg_miss_distance': ga_results['avg_miss_distance'],
            'worst_miss_distance': ga_results['worst_miss_distance'],
            'computation_time': ga_results['computation_time'],
            'monte_carlo': {
                'mean_miss': mc_ga['mean_miss_distance'],
                'std_miss': mc_ga['std_miss_distance'],
                'success_rate': mc_ga['success_rate'],
                'collision_probability': mc_ga['collision_probability']
            }
        },
        'pso_results': {
            'best_fitness': pso_results['best_fitness'],
            'delta_v': pso_results['best_maneuver']['delta_v_magnitude'],
            'maneuver_time': pso_results['best_maneuver']['time_step'] * Config.TIME_STEP,
            'maneuver_angle_deg': np.rad2deg(pso_results['best_maneuver']['delta_v_angle']),
            'avg_miss_distance': pso_results['avg_miss_distance'],
            'worst_miss_distance': pso_results['worst_miss_distance'],
            'computation_time': pso_results['computation_time'],
            'monte_carlo': {
                'mean_miss': mc_pso['mean_miss_distance'],
                'std_miss': mc_pso['std_miss_distance'],
                'success_rate': mc_pso['success_rate'],
                'collision_probability': mc_pso['collision_probability']
            }
        },
        'performance_metrics': metrics
    }
    
    save_results(results, "results/optimization_results.txt")
    
    # Save LaTeX table
    latex_table = generate_latex_table(ga_results, pso_results, metrics, 
                                       collision_info_before[0][1])
    with open("results/latex_table.tex", 'w') as f:
        f.write(latex_table)
    print("LaTeX table saved to results/latex_table.tex")
    
    # Also save raw data
    np.savez('results/optimization_data.npz',
             ga_fitness_history=ga_results['fitness_history'],
             pso_fitness_history=pso_results['fitness_history'],
             ga_best_solution=ga_results['best_solution'],
             pso_best_solution=pso_results['best_solution'],
             mc_ga_distances=mc_ga['all_distances'],
             mc_pso_distances=mc_pso['all_distances'])
    
    print("Results saved to results/ directory")


def main():
    """Main execution function"""
    
    # Print header
    print_header()
    
    # Configuration options
    NUM_DEBRIS = 2  # 1 or 2
    WITH_UNCERTAINTY = True  # True or False
    GENERATE_PARETO = True  # Set to True to generate Pareto front (takes longer)
    
    print(f"Configuration:")
    print(f"  • Number of debris objects: {NUM_DEBRIS}")
    print(f"  • Uncertainty modeling: {'Enabled' if WITH_UNCERTAINTY else 'Disabled'}")
    print(f"  • Pareto front generation: {'Enabled' if GENERATE_PARETO else 'Disabled'}")
    
    # Step 1: Create baseline scenario
    print("\n" + "-"*80)
    print("INITIALIZING SIMULATION")
    print("-"*80)
    
    scenario_baseline = CollisionScenario(num_debris=NUM_DEBRIS, with_uncertainty=WITH_UNCERTAINTY)
    scenario_baseline.propagate_all()
    
    # Analyze baseline
    collision_info_before = analyze_baseline_scenario(scenario_baseline)
    scenario_info = scenario_baseline.get_scenario_info()
    
    # Step 2: Run optimizations
    print("\n" + "-"*80)
    print("RUNNING OPTIMIZATIONS")
    print("-"*80)
    
    optimization_results = run_optimization(scenario_baseline, algorithm_name="both")
    ga_results = optimization_results['ga']
    pso_results = optimization_results['pso']
    
    # Step 3: Apply maneuvers
    print("\n" + "-"*80)
    print("APPLYING OPTIMAL MANEUVERS")
    print("-"*80)
    
    scenario_after_ga = apply_and_evaluate_maneuver(
        scenario_baseline, ga_results['best_maneuver'], "GA"
    )
    
    scenario_after_pso = apply_and_evaluate_maneuver(
        scenario_baseline, pso_results['best_maneuver'], "PSO"
    )
    
    # Step 4: Monte Carlo Robustness Analysis
    print("\n" + "-"*80)
    print("STATISTICAL ROBUSTNESS ANALYSIS")
    print("-"*80)
    
    print("\nAnalyzing GA maneuver robustness...")
    mc_ga = monte_carlo_analysis(scenario_baseline, ga_results['best_maneuver'], num_samples=200)
    
    print("\nAnalyzing PSO maneuver robustness...")
    mc_pso = monte_carlo_analysis(scenario_baseline, pso_results['best_maneuver'], num_samples=200)
    
    # Step 5: Performance Metrics
    print("\n" + "-"*80)
    print("CALCULATING PERFORMANCE METRICS")
    print("-"*80)
    
    # Get actual post-maneuver miss distances
    collision_info_ga = scenario_after_ga.check_collisions()
    collision_info_pso = scenario_after_pso.check_collisions()
    
    baseline_miss = collision_info_before[0][1]  # First debris miss distance
    ga_actual_miss = collision_info_ga[0][1]
    pso_actual_miss = collision_info_pso[0][1]
    
    # Update results with actual values
    ga_results['actual_miss_distance'] = ga_actual_miss
    pso_results['actual_miss_distance'] = pso_actual_miss
    
    metrics = calculate_performance_metrics(ga_results, pso_results, baseline_miss)
    
    # Calculate actual improvements
    ga_actual_improvement = ga_actual_miss - baseline_miss
    pso_actual_improvement = pso_actual_miss - baseline_miss
    ga_actual_improvement_pct = (ga_actual_improvement / baseline_miss) * 100
    pso_actual_improvement_pct = (pso_actual_improvement / baseline_miss) * 100
    
    print(f"\nPerformance Comparison:")
    print(f"  Baseline Miss Distance: {baseline_miss:.1f} m (CRITICAL)")
    print(f"  GA Actual Miss Distance: {ga_actual_miss:.1f} m")
    print(f"  PSO Actual Miss Distance: {pso_actual_miss:.1f} m")
    print(f"\n  GA Improvement: +{ga_actual_improvement:.1f} m ({ga_actual_improvement_pct:.1f}%)")
    print(f"  PSO Improvement: +{pso_actual_improvement:.1f} m ({pso_actual_improvement_pct:.1f}%)")
    print(f"\n  Best Algorithm: {metrics['best_algorithm']}")
    print(f"  Fitness Advantage: {metrics['fitness_advantage']:.4f}")
    print(f"  GA Fuel Efficiency: {metrics['ga_fuel_efficiency']:.2f} m/s per m/s")
    print(f"  PSO Fuel Efficiency: {metrics['pso_fuel_efficiency']:.2f} m/s per m/s")
    
    # Step 6: Generate visualizations
    print("\n" + "-"*80)
    print("GENERATING VISUALIZATIONS")
    print("-"*80)
    
    generate_all_visualizations(
        scenario_baseline, scenario_after_ga, scenario_after_pso,
        ga_results, pso_results, mc_ga, mc_pso, generate_pareto=GENERATE_PARETO
    )
    
    # Step 7: Save results
    print("\n" + "-"*80)
    print("SAVING RESULTS")
    print("-"*80)
    
    save_comprehensive_results(scenario_info, ga_results, pso_results, 
                              collision_info_before, metrics, mc_ga, mc_pso)
    
    # Final summary
    print("\n" + "-"*80)
    print(f"\nCompletion Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print(f"\n{'-'*80}")
   
    print(f"\n1. BASELINE SCENARIO:")
    print(f"   • Miss Distance (no maneuver): {baseline_miss:.2f} m")
    print(f"   • Risk Level: CRITICAL")
    
    print(f"\n2. GENETIC ALGORITHM RESULTS:")
    print(f"   • Best Fitness: {ga_results['best_fitness']:.4f}")
    print(f"   • Delta-V: {ga_results['best_maneuver']['delta_v_magnitude']:.3f} m/s")
    print(f"   • Predicted Miss Distance: {ga_results['avg_miss_distance']:.1f} ± {mc_ga['std_miss_distance']:.1f} m")
    print(f"   • Actual Miss Distance: {ga_results['actual_miss_distance']:.1f} m")
    print(f"   • Success Rate: {mc_ga['success_rate']*100:.1f}%")
    print(f"   • Improvement: +{ga_results['actual_miss_distance'] - baseline_miss:.1f} m ({((ga_results['actual_miss_distance'] - baseline_miss)/baseline_miss*100):.1f}%)")
    
    print(f"\n3. PARTICLE SWARM OPTIMIZATION RESULTS:")
    print(f"   • Best Fitness: {pso_results['best_fitness']:.4f}")
    print(f"   • Delta-V: {pso_results['best_maneuver']['delta_v_magnitude']:.3f} m/s")
    print(f"   • Predicted Miss Distance: {pso_results['avg_miss_distance']:.1f} ± {mc_pso['std_miss_distance']:.1f} m")
    print(f"   • Actual Miss Distance: {pso_results['actual_miss_distance']:.1f} m")
    print(f"   • Success Rate: {mc_pso['success_rate']*100:.1f}%")
    print(f"   • Improvement: +{pso_results['actual_miss_distance'] - baseline_miss:.1f} m ({((pso_results['actual_miss_distance'] - baseline_miss)/baseline_miss*100):.1f}%)")
    
    print(f"\n4. ALGORITHM COMPARISON:")
    print(f"   • Winner: {metrics['best_algorithm']}")
    print(f"   • Fitness Advantage: {metrics['fitness_advantage']:.4f}")
    print(f"   • GA Computation Time: {ga_results['computation_time']:.2f}s")
    print(f"   • PSO Computation Time: {pso_results['computation_time']:.2f}s")
    
    print(f"\n5. NOVELTY CONTRIBUTIONS:")
    print(f"    Uncertainty modeling ({Config.NUM_UNCERTAINTY_SAMPLES} Monte Carlo samples)")
    print(f"    Multi-objective optimization (safety vs fuel trade-off)")
    print(f"    Statistical robustness analysis")
    if GENERATE_PARETO:
        print(f"    Pareto front generation (25 optimal solutions)")
    print(f"    Comparative GA vs PSO study")
    
    

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run main program
    main()