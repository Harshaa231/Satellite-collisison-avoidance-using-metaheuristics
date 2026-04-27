"""
Metaheuristic optimization algorithms: Genetic Algorithm and Particle Swarm Optimization
"""

import numpy as np
from typing import Tuple, List, Dict
from utils import Config, decode_maneuver, ensure_bounds, objective_function


class GeneticAlgorithm:
    """Genetic Algorithm for collision avoidance maneuver optimization"""
    
    def __init__(self, scenario, population_size: int = Config.GA_POPULATION_SIZE,
                 generations: int = Config.GA_GENERATIONS):
        """
        Initialize GA
        
        Args:
            scenario: CollisionScenario object
            population_size: Number of individuals
            generations: Number of generations
        """
        self.scenario = scenario
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = Config.GA_CROSSOVER_RATE
        self.mutation_rate = Config.GA_MUTATION_RATE
        self.elite_size = Config.GA_ELITE_SIZE
        
        # Chromosome: [time_fraction, delta_v_magnitude, delta_v_angle]
        self.chromosome_size = 3
        
        # Track evolution
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_solution = None
        self.best_fitness = -np.inf
    
    def initialize_population(self) -> np.ndarray:
        """Create initial random population with good diversity"""
        population = np.zeros((self.population_size, self.chromosome_size))
        
        # Initialize with diverse solutions across the search space
        for i in range(self.population_size):
            # Time: spread across the simulation
            population[i, 0] = np.random.uniform(0.15, 0.85)  # Avoid very early/late
            
            # Delta-V: use logarithmic distribution for better coverage
            population[i, 1] = Config.MIN_DELTA_V + (Config.MAX_DELTA_V - Config.MIN_DELTA_V) * np.random.beta(2, 5)
            
            # Angle: uniform distribution
            population[i, 2] = np.random.uniform(-np.pi, np.pi)
        
        return population
    
    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate fitness for entire population
        
        Args:
            population: Population array
            
        Returns:
            Fitness values
        """
        fitness = np.zeros(self.population_size)
        
        for i, chromosome in enumerate(population):
            maneuver = decode_maneuver(chromosome)
            
            # Evaluate with uncertainty
            avg_miss_dist, worst_miss_dist = self.scenario.evaluate_maneuver(
                maneuver['time_step'],
                maneuver['delta_v_magnitude'],
                maneuver['delta_v_angle'],
                num_samples=Config.NUM_UNCERTAINTY_SAMPLES if self.scenario.with_uncertainty else 1
            )
            
            # Use average miss distance for fitness (more robust)
            fitness[i] = objective_function(avg_miss_dist, maneuver['delta_v_magnitude'])
        
        return fitness
    
    def selection(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """
        Tournament selection
        
        Args:
            population: Current population
            fitness: Fitness values
            
        Returns:
            Selected parents
        """
        tournament_size = 3
        selected = np.zeros_like(population)
        
        for i in range(self.population_size):
            # Random tournament
            candidates = np.random.choice(self.population_size, tournament_size, replace=False)
            winner = candidates[np.argmax(fitness[candidates])]
            selected[i] = population[winner]
        
        return selected
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulated binary crossover (SBX)
        
        Args:
            parent1: First parent
            parent2: Second parent
            
        Returns:
            Two offspring
        """
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        offspring1 = np.zeros(self.chromosome_size)
        offspring2 = np.zeros(self.chromosome_size)
        
        eta = 2  # Distribution index
        
        for i in range(self.chromosome_size):
            if abs(parent1[i] - parent2[i]) > 1e-6:
                u = np.random.random()
                if u <= 0.5:
                    beta = (2 * u) ** (1 / (eta + 1))
                else:
                    beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))
                
                offspring1[i] = 0.5 * ((1 + beta) * parent1[i] + (1 - beta) * parent2[i])
                offspring2[i] = 0.5 * ((1 - beta) * parent1[i] + (1 + beta) * parent2[i])
            else:
                offspring1[i] = parent1[i]
                offspring2[i] = parent2[i]
        
        return ensure_bounds(offspring1), ensure_bounds(offspring2)
    
    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """
        IMPROVED Polynomial mutation with adaptive step size
        
        Args:
            chromosome: Individual to mutate
            
        Returns:
            Mutated chromosome
        """
        mutated = chromosome.copy()
        eta = 20  # Distribution index
        
        for i in range(self.chromosome_size):
            if np.random.random() < self.mutation_rate:
                u = np.random.random()
                
                if u < 0.5:
                    delta = (2 * u) ** (1 / (eta + 1)) - 1
                else:
                    delta = 1 - (2 * (1 - u)) ** (1 / (eta + 1))
                
                # Apply mutation with LARGER steps for better exploration
                if i == 0:  # time fraction
                    mutated[i] += delta * 0.3  # Increased from 0.2
                elif i == 1:  # delta-v magnitude
                    mutated[i] += delta * Config.MAX_DELTA_V * 0.3  # Increased from 0.1
                else:  # angle
                    mutated[i] += delta * np.pi * 0.4  # Increased from 0.1
        
        return ensure_bounds(mutated)
    
    def optimize(self) -> Dict:
        """
        Run genetic algorithm optimization
        
        Returns:
            Dictionary with optimization results
        """
        print("\n" + "-"*60)
        print("GENETIC ALGORITHM OPTIMIZATION")
        print("-"*60)
        
        # Initialize
        population = self.initialize_population()
        
        for generation in range(self.generations):
            # Evaluate
            fitness = self.evaluate_population(population)
            
            # Track best
            best_idx = np.argmax(fitness)
            if fitness[best_idx] > self.best_fitness:
                self.best_fitness = fitness[best_idx]
                self.best_solution = population[best_idx].copy()
            
            self.best_fitness_history.append(self.best_fitness)
            self.avg_fitness_history.append(np.mean(fitness))
            
            # Print progress
            if generation % 10 == 0 or generation == self.generations - 1:
                best_maneuver = decode_maneuver(self.best_solution)
                print(f"Generation {generation:3d}: Best Fitness = {self.best_fitness:.4f}, "
                      f"Avg Fitness = {np.mean(fitness):.4f} | "
                      f"ΔV={best_maneuver['delta_v_magnitude']:.2f}m/s, "
                      f"Time={best_maneuver['time_step']*Config.TIME_STEP:.0f}s")
            
            # Elitism: preserve best individuals
            elite_indices = np.argsort(fitness)[-self.elite_size:]
            elite = population[elite_indices].copy()
            
            # Selection
            parents = self.selection(population, fitness)
            
            # Create new population
            new_population = []
            
            # Add elite
            for elite_individual in elite:
                new_population.append(elite_individual)
            
            # Crossover and mutation
            while len(new_population) < self.population_size:
                idx1, idx2 = np.random.choice(self.population_size, 2, replace=False)
                offspring1, offspring2 = self.crossover(parents[idx1], parents[idx2])
                
                offspring1 = self.mutate(offspring1)
                offspring2 = self.mutate(offspring2)
                
                new_population.append(offspring1)
                if len(new_population) < self.population_size:
                    new_population.append(offspring2)
            
            population = np.array(new_population)
        
        # Final results with detailed analysis
        best_maneuver = decode_maneuver(self.best_solution)
        avg_miss, worst_miss = self.scenario.evaluate_maneuver(
            best_maneuver['time_step'],
            best_maneuver['delta_v_magnitude'],
            best_maneuver['delta_v_angle'],
            num_samples=Config.NUM_UNCERTAINTY_SAMPLES if self.scenario.with_uncertainty else 1
        )
        
        print(f"\n{'='*60}")
        print(f"GA OPTIMIZATION COMPLETE")
        print(f"{'-'*60}")
        print(f"Best Fitness: {self.best_fitness:.4f}")
        print(f"\nOptimal Maneuver:")
        print(f"  • Time: {best_maneuver['time_step']*Config.TIME_STEP:.0f}s ({best_maneuver['time_step']*Config.TIME_STEP/60:.1f} min)")
        print(f"  • Delta-V: {best_maneuver['delta_v_magnitude']:.3f} m/s")
        print(f"  • Angle: {np.rad2deg(best_maneuver['delta_v_angle']):.1f}°")
        print(f"\nSafety Performance:")
        print(f"  • Average Miss Distance: {avg_miss:.1f} m")
        print(f"  • Worst-case Miss Distance: {worst_miss:.1f} m")
        print("*" * 60)
        
        return {
            'algorithm': 'Genetic Algorithm',
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'best_maneuver': best_maneuver,
            'avg_miss_distance': avg_miss,
            'worst_miss_distance': worst_miss,
            'fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history
        }


class ParticleSwarmOptimization:
    """Particle Swarm Optimization for collision avoidance maneuver optimization"""
    
    def __init__(self, scenario, population_size: int = Config.PSO_POPULATION_SIZE,
                 iterations: int = Config.PSO_ITERATIONS):
        """
        Initialize PSO
        
        Args:
            scenario: CollisionScenario object
            population_size: Number of particles (swarm size)
            iterations: Number of iterations
        """
        self.scenario = scenario
        self.population_size = population_size
        self.iterations = iterations
        self.w = Config.PSO_INERTIA_WEIGHT
        self.c1 = Config.PSO_COGNITIVE_COEFF
        self.c2 = Config.PSO_SOCIAL_COEFF
        
        # Particle dimensions: [time_fraction, delta_v_magnitude, delta_v_angle]
        self.dimensions = 3
        
        # Swarm state
        self.particles = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_fitness = -np.inf
        
        # Track evolution
        self.best_fitness_history = []
        self.avg_fitness_history = []
    
    def initialize_swarm(self):
        """Initialize particle positions and velocities with better diversity"""
        self.particles = np.zeros((self.population_size, self.dimensions))
        self.velocities = np.zeros((self.population_size, self.dimensions))
        
        # Initialize particles with diverse starting positions
        for i in range(self.population_size):
            # Time: spread across simulation
            self.particles[i, 0] = np.random.uniform(0.15, 0.85)
            
            # Delta-V: use beta distribution for good coverage
            self.particles[i, 1] = Config.MIN_DELTA_V + (Config.MAX_DELTA_V - Config.MIN_DELTA_V) * np.random.beta(2, 5)
            
            # Angle: uniform distribution
            self.particles[i, 2] = np.random.uniform(-np.pi, np.pi)
            
            # Initialize velocities (small random values)
            self.velocities[i, 0] = np.random.uniform(-0.15, 0.15)
            self.velocities[i, 1] = np.random.uniform(-0.8, 0.8)
            self.velocities[i, 2] = np.random.uniform(-0.3, 0.3)
        
        # Initialize personal bests
        self.personal_best_positions = self.particles.copy()
        self.personal_best_fitness = np.full(self.population_size, -np.inf)
    
    def evaluate_particle(self, particle: np.ndarray) -> float:
        """
        Evaluate fitness for a single particle
        
        Args:
            particle: Particle position
            
        Returns:
            Fitness value
        """
        maneuver = decode_maneuver(particle)
        
        avg_miss_dist, _ = self.scenario.evaluate_maneuver(
            maneuver['time_step'],
            maneuver['delta_v_magnitude'],
            maneuver['delta_v_angle'],
            num_samples=Config.NUM_UNCERTAINTY_SAMPLES if self.scenario.with_uncertainty else 1
        )
        
        return objective_function(avg_miss_dist, maneuver['delta_v_magnitude'])
    
    def update_particle(self, i: int, iteration: int):
        """
        IMPROVED particle update with adaptive inertia weight
        
        Args:
            i: Particle index
            iteration: Current iteration number
        """
        # Adaptive inertia weight - decreases over time for better exploitation
        w_max = 0.9
        w_min = 0.4
        w = w_max - (w_max - w_min) * iteration / self.iterations
        
        # Random factors
        r1 = np.random.random(self.dimensions)
        r2 = np.random.random(self.dimensions)
        
        # Update velocity with adaptive inertia
        cognitive = self.c1 * r1 * (self.personal_best_positions[i] - self.particles[i])
        social = self.c2 * r2 * (self.global_best_position - self.particles[i])
        
        self.velocities[i] = w * self.velocities[i] + cognitive + social
        
        # Velocity clamping - adjusted for better exploration
        max_velocities = np.array([0.3, 1.5, 0.8])  # Increased limits
        self.velocities[i] = np.clip(self.velocities[i], -max_velocities, max_velocities)
        
        # Update position
        self.particles[i] = self.particles[i] + self.velocities[i]
        self.particles[i] = ensure_bounds(self.particles[i])
    
    def optimize(self) -> Dict:
        """
        Run PSO optimization
        
        Returns:
            Dictionary with optimization results
        """
        print("\n" + "-"*60)
        print("PARTICLE SWARM OPTIMIZATION")
        print("-"*60)
        
        # Initialize swarm
        self.initialize_swarm()
        
        for iteration in range(self.iterations):
            # Evaluate all particles
            fitness_values = np.array([self.evaluate_particle(p) for p in self.particles])
            
            # Update personal and global bests
            for i in range(self.population_size):
                if fitness_values[i] > self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness_values[i]
                    self.personal_best_positions[i] = self.particles[i].copy()
                
                if fitness_values[i] > self.global_best_fitness:
                    self.global_best_fitness = fitness_values[i]
                    self.global_best_position = self.particles[i].copy()
            
            self.best_fitness_history.append(self.global_best_fitness)
            self.avg_fitness_history.append(np.mean(fitness_values))
            
            # Print progress
            if iteration % 10 == 0 or iteration == self.iterations - 1:
                best_maneuver = decode_maneuver(self.global_best_position)
                print(f"Iteration {iteration:3d}: Best Fitness = {self.global_best_fitness:.4f}, "
                      f"Avg Fitness = {np.mean(fitness_values):.4f} | "
                      f"ΔV={best_maneuver['delta_v_magnitude']:.2f}m/s, "
                      f"Time={best_maneuver['time_step']*Config.TIME_STEP:.0f}s")
            
            # Update all particles with adaptive parameters
            for i in range(self.population_size):
                self.update_particle(i, iteration)
        
        # Final results
        best_maneuver = decode_maneuver(self.global_best_position)
        avg_miss, worst_miss = self.scenario.evaluate_maneuver(
            best_maneuver['time_step'],
            best_maneuver['delta_v_magnitude'],
            best_maneuver['delta_v_angle'],
            num_samples=Config.NUM_UNCERTAINTY_SAMPLES if self.scenario.with_uncertainty else 1
        )
        
        print(f"\nOptimization Complete!")
        print(f"Best Fitness: {self.global_best_fitness:.4f}")
        print(f"Best Maneuver: Time={best_maneuver['time_step']*Config.TIME_STEP:.0f}s, "
              f"ΔV={best_maneuver['delta_v_magnitude']:.3f} m/s, "
              f"Angle={np.rad2deg(best_maneuver['delta_v_angle']):.1f}°")
        print(f"Average Miss Distance: {avg_miss:.1f} m")
        print(f"Worst-case Miss Distance: {worst_miss:.1f} m")
        
        return {
            'algorithm': 'Particle Swarm Optimization',
            'best_solution': self.global_best_position,
            'best_fitness': self.global_best_fitness,
            'best_maneuver': best_maneuver,
            'avg_miss_distance': avg_miss,
            'worst_miss_distance': worst_miss,
            'fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history
        }


def generate_pareto_front(scenario, num_points: int = 25) -> Tuple[List, List]:
    """
    Generate Pareto front by varying safety-fuel trade-off weights
    
    Args:
        scenario: CollisionScenario object
        num_points: Number of points on Pareto front
        
    Returns:
        Lists of delta-v values and miss distances
    """
    print("\n" + "-"*60)
    print("GENERATING PARETO FRONT")
    print("-"*60)
    print(f"Computing {num_points} Pareto-optimal solutions")
    
    pareto_delta_v = []
    pareto_miss_distance = []
    
    # Vary weights from fuel-focused to safety-focused
    weight_safety_range = np.linspace(0.1, 0.95, num_points)
    
    for i, w_safety in enumerate(weight_safety_range):
        w_fuel = 1.0 - w_safety
        
        # Temporarily update config weights
        original_w_safety = Config.WEIGHT_SAFETY
        original_w_fuel = Config.WEIGHT_FUEL
        Config.WEIGHT_SAFETY = w_safety
        Config.WEIGHT_FUEL = w_fuel
        
        # Run quick GA optimization with smaller parameters for speed
        ga = GeneticAlgorithm(scenario, population_size=25, generations=30)
        result = ga.optimize()
        
        pareto_delta_v.append(result['best_maneuver']['delta_v_magnitude'])
        pareto_miss_distance.append(result['avg_miss_distance'])
        
        print(f"  Point {i+1}/{num_points}: Safety={w_safety:.2f}, Fuel={w_fuel:.2f} | "
              f"ΔV={result['best_maneuver']['delta_v_magnitude']:.3f} m/s, "
              f"Miss={result['avg_miss_distance']:.1f} m")
        
        # Restore original weights
        Config.WEIGHT_SAFETY = original_w_safety
        Config.WEIGHT_FUEL = original_w_fuel
    
    print(f"\n Pareto front generation complete!")
    print(f"  Range: ΔV [{min(pareto_delta_v):.3f} - {max(pareto_delta_v):.3f}] m/s")
    print(f"         Miss [{min(pareto_miss_distance):.1f} - {max(pareto_miss_distance):.1f}] m")
    
    return pareto_delta_v, pareto_miss_distance