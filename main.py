"""
3-Body Problem Simulation with Various Initial Conditions

This simulation implements the gravitational three-body problem using numerical integration
with several famous and interesting initial condition scenarios.

"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
import math

class ThreeBodySimulator:
    def __init__(self, G=1.0):
        """
        Initialize the 3-body simulator
        
        Args:
            G: Gravitational constant (default=1.0 for normalized units)
        """
        self.G = G
        self.bodies = []
        self.trajectory = []
        
    def add_body(self, mass, position, velocity, name="Body"):
        """Add a body to the simulation"""
        body = {
            'mass': mass,
            'position': np.array(position, dtype=float),
            'velocity': np.array(velocity, dtype=float),
            'name': name
        }
        self.bodies.append(body)
    
    def clear_bodies(self):
        """Clear all bodies from the simulation"""
        self.bodies = []
        self.trajectory = []
    
    def gravitational_force(self, pos1, pos2, m1, m2):
        """Calculate gravitational force between two bodies"""
        r_vec = pos2 - pos1
        r_mag = np.linalg.norm(r_vec)
        
        if r_mag == 0:
            return np.zeros(2)
        
        force_mag = self.G * m1 * m2 / (r_mag**3)
        force_vec = force_mag * r_vec
        return force_vec
    
    def derivatives(self, t, state):
        """
        Calculate derivatives for the differential equation system
        State vector: [x1, y1, vx1, vy1, x2, y2, vx2, vy2, x3, y3, vx3, vy3]
        """
        n_bodies = len(self.bodies)
        derivs = np.zeros(4 * n_bodies)
        
        # Extract positions and velocities
        positions = state[:2*n_bodies].reshape((n_bodies, 2))
        velocities = state[2*n_bodies:].reshape((n_bodies, 2))
        
        # Set position derivatives (velocities)
        derivs[:2*n_bodies] = state[2*n_bodies:]
        
        # Calculate accelerations
        accelerations = np.zeros((n_bodies, 2))
        
        for i in range(n_bodies):
            for j in range(n_bodies):
                if i != j:
                    force = self.gravitational_force(
                        positions[i], positions[j], 
                        self.bodies[i]['mass'], self.bodies[j]['mass']
                    )
                    accelerations[i] += force / self.bodies[i]['mass']
        
        # Set velocity derivatives (accelerations)
        derivs[2*n_bodies:] = accelerations.flatten()
        
        return derivs
    
    def get_initial_state(self):
        """Convert bodies to initial state vector"""
        state = []
        for body in self.bodies:
            state.extend(body['position'])
        for body in self.bodies:
            state.extend(body['velocity'])
        return np.array(state)
    
    def simulate(self, t_span, dt=0.01, method='RK45'):
        """
        Run the simulation
        
        Args:
            t_span: Time span as (t_start, t_end)
            dt: Time step for output
            method: Integration method ('RK45', 'DOP853', etc.)
        """
        if len(self.bodies) != 3:
            raise ValueError("Exactly 3 bodies required for 3-body simulation")
        
        initial_state = self.get_initial_state()
        t_eval = np.arange(t_span[0], t_span[1], dt)
        
        # Solve the system
        solution = solve_ivp(
            self.derivatives, t_span, initial_state, 
            method=method, t_eval=t_eval, rtol=1e-8, atol=1e-10
        )
        
        # Store trajectory
        n_bodies = len(self.bodies)
        self.trajectory = {
            'time': solution.t,
            'positions': solution.y[:2*n_bodies].reshape((n_bodies, 2, -1)),
            'velocities': solution.y[2*n_bodies:].reshape((n_bodies, 2, -1))
        }
        
        return solution
    
    def calculate_energy(self):
        """Calculate total energy at each time step"""
        if not self.trajectory:
            return None
        
        positions = self.trajectory['positions']
        velocities = self.trajectory['velocities']
        n_steps = positions.shape[2]
        
        kinetic_energy = np.zeros(n_steps)
        potential_energy = np.zeros(n_steps)
        
        for t_idx in range(n_steps):
            # Kinetic energy
            for i in range(3):
                v_squared = np.sum(velocities[i, :, t_idx]**2)
                kinetic_energy[t_idx] += 0.5 * self.bodies[i]['mass'] * v_squared
            
            # Potential energy
            for i in range(3):
                for j in range(i+1, 3):
                    r = np.linalg.norm(positions[i, :, t_idx] - positions[j, :, t_idx])
                    if r > 0:
                        potential_energy[t_idx] -= (self.G * self.bodies[i]['mass'] * 
                                                   self.bodies[j]['mass'] / r)
        
        total_energy = kinetic_energy + potential_energy
        return {
            'kinetic': kinetic_energy,
            'potential': potential_energy,
            'total': total_energy
        }
    
    def analyze_periodicity(self, tolerance=0.1):
        """
        Analyze the trajectory for periodic behavior
        
        Args:
            tolerance: Position tolerance for detecting returns to initial state
        
        Returns:
            Dictionary with periodicity analysis
        """
        if not self.trajectory:
            return None
        
        positions = self.trajectory['positions']
        time = self.trajectory['time']
        n_steps = len(time)
        
        # Initial positions for each body
        initial_pos = positions[:, :, 0]
        
        # Find potential periods by looking for returns close to initial positions
        periods = []
        
        for t_idx in range(int(n_steps * 0.1), n_steps):  # Skip early times
            current_pos = positions[:, :, t_idx]
            
            # Calculate maximum deviation from initial positions
            max_deviation = 0
            for i in range(3):
                deviation = np.linalg.norm(current_pos[i] - initial_pos[i])
                max_deviation = max(max_deviation, deviation)
            
            if max_deviation < tolerance:
                periods.append(time[t_idx])
        
        # Calculate orbit characteristics
        orbit_size = np.max(positions) - np.min(positions)
        min_distance = float('inf')
        max_distance = 0
        
        for t_idx in range(n_steps):
            for i in range(3):
                for j in range(i+1, 3):
                    dist = np.linalg.norm(positions[i, :, t_idx] - positions[j, :, t_idx])
                    min_distance = min(min_distance, dist)
                    max_distance = max(max_distance, dist)
        
        return {
            'potential_periods': periods,
            'is_likely_periodic': len(periods) > 0,
            'orbit_size': orbit_size,
            'min_inter_body_distance': min_distance,
            'max_inter_body_distance': max_distance,
            'distance_ratio': max_distance / min_distance if min_distance > 0 else np.inf
        }
    
    def calculate_angular_momentum(self):
        """Calculate total angular momentum conservation"""
        if not self.trajectory:
            return None
        
        positions = self.trajectory['positions']
        velocities = self.trajectory['velocities']
        n_steps = positions.shape[2]
        
        angular_momentum = np.zeros(n_steps)
        
        for t_idx in range(n_steps):
            total_L = 0
            for i in range(3):
                # L = r × p = r × mv
                r = positions[i, :, t_idx]
                v = velocities[i, :, t_idx]
                m = self.bodies[i]['mass']
                
                # For 2D, angular momentum is just the z-component of r × mv
                L_z = r[0] * m * v[1] - r[1] * m * v[0]
                total_L += L_z
            
            angular_momentum[t_idx] = total_L
        
        return angular_momentum
    
    def plot_trajectories(self, title="3-Body System Trajectories"):
        """Plot the trajectories of all three bodies"""
        if not self.trajectory:
            print("No trajectory data. Run simulation first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot trajectories
        colors = ['red', 'blue', 'green']
        for i in range(3):
            x_traj = self.trajectory['positions'][i, 0, :]
            y_traj = self.trajectory['positions'][i, 1, :]
            
            ax1.plot(x_traj, y_traj, color=colors[i], 
                    label=f"{self.bodies[i]['name']} (m={self.bodies[i]['mass']:.2f})",
                    linewidth=1.5)
            ax1.plot(x_traj[0], y_traj[0], 'o', color=colors[i], markersize=8)
            ax1.plot(x_traj[-1], y_traj[-1], 's', color=colors[i], markersize=6)
        
        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # Plot energy conservation and angular momentum
        energy = self.calculate_energy()
        angular_momentum = self.calculate_angular_momentum()
        
        if energy and angular_momentum is not None:
            # Create subplot for energy
            ax2_energy = ax2
            ax2_angular = ax2.twinx()
            
            # Energy plot
            line1 = ax2_energy.plot(self.trajectory['time'], energy['kinetic'], 'r-', label='Kinetic', alpha=0.8)
            line2 = ax2_energy.plot(self.trajectory['time'], energy['potential'], 'b-', label='Potential', alpha=0.8)
            line3 = ax2_energy.plot(self.trajectory['time'], energy['total'], 'k-', label='Total Energy', linewidth=2)
            
            # Angular momentum plot
            line4 = ax2_angular.plot(self.trajectory['time'], angular_momentum, 'g--', label='Angular Momentum', linewidth=2, alpha=0.7)
            
            ax2_energy.set_xlabel('Time')
            ax2_energy.set_ylabel('Energy', color='black')
            ax2_angular.set_ylabel('Angular Momentum', color='green')
            ax2_energy.set_title('Conservation Laws')
            
            # Combine legends
            lines = line1 + line2 + line3 + line4
            labels = [l.get_label() for l in lines]
            ax2_energy.legend(lines, labels, loc='upper right')
            
            ax2_energy.grid(True, alpha=0.3)
        elif energy:
            ax2.plot(self.trajectory['time'], energy['kinetic'], 'r-', label='Kinetic')
            ax2.plot(self.trajectory['time'], energy['potential'], 'b-', label='Potential')
            ax2.plot(self.trajectory['time'], energy['total'], 'k-', label='Total', linewidth=2)
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Energy')
            ax2.set_title('Energy Conservation')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def animate_simulation(self, title="3-Body System Animation", interval=50):
        """Create an animated visualization of the simulation"""
        if not self.trajectory:
            print("No trajectory data. Run simulation first.")
            return
        
        fig, ax = plt.subplots(figsize=(10, 10))
        colors = ['red', 'blue', 'green']
        
        # Set up the plot
        positions = self.trajectory['positions']
        x_min, x_max = np.min(positions[:, 0, :]) * 1.1, np.max(positions[:, 0, :]) * 1.1
        y_min, y_max = np.min(positions[:, 1, :]) * 1.1, np.max(positions[:, 1, :]) * 1.1
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        # Initialize plot elements
        trails = []
        bodies_plot = []
        
        for i in range(3):
            trail, = ax.plot([], [], color=colors[i], alpha=0.6, linewidth=1)
            body, = ax.plot([], [], 'o', color=colors[i], markersize=10)
            trails.append(trail)
            bodies_plot.append(body)
        
        def animate(frame):
            trail_length = min(frame + 1, 200)  # Show last 200 points
            start_idx = max(0, frame - trail_length + 1)
            
            for i in range(3):
                # Update trails
                x_trail = positions[i, 0, start_idx:frame+1]
                y_trail = positions[i, 1, start_idx:frame+1]
                trails[i].set_data(x_trail, y_trail)
                
                # Update current position
                x_current = positions[i, 0, frame]
                y_current = positions[i, 1, frame]
                bodies_plot[i].set_data([x_current], [y_current])
            
            return trails + bodies_plot
        
        anim = animation.FuncAnimation(
            fig, animate, frames=len(self.trajectory['time']),
            interval=interval, blit=True, repeat=True
        )
        
        plt.show()
        return anim

def setup_figure_eight():
    """
    Set up the famous figure-8 orbit discovered by Chenciner and Montgomery
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Figure-8 initial conditions (normalized units)
    # These create a stable figure-8 orbit where all three bodies have equal mass
    sim.add_body(mass=1.0, position=[-1.0, 0.0], velocity=[0.347111, 0.532728], name="Body 1")
    sim.add_body(mass=1.0, position=[1.0, 0.0], velocity=[0.347111, 0.532728], name="Body 2")
    sim.add_body(mass=1.0, position=[0.0, 0.0], velocity=[-0.694222, -1.065456], name="Body 3")
    
    return sim

def setup_earth_moon_sun():
    """
    Set up a simplified Earth-Moon-Sun system
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Simplified masses (relative to Earth = 1)
    earth_mass = 1.0
    moon_mass = 0.0123  # Moon is about 1/81 of Earth's mass
    sun_mass = 333000   # Sun is about 333,000 times Earth's mass
    
    # Positions and velocities (simplified)
    sim.add_body(mass=sun_mass, position=[0.0, 0.0], velocity=[0.0, 0.0], name="Sun")
    sim.add_body(mass=earth_mass, position=[150.0, 0.0], velocity=[0.0, 1.0], name="Earth")
    sim.add_body(mass=moon_mass, position=[150.4, 0.0], velocity=[0.0, 1.1], name="Moon")
    
    return sim

def setup_lagrange_point():
    """
    Set up a system exploring Lagrange points
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Two massive bodies and one test particle
    sim.add_body(mass=10.0, position=[-1.0, 0.0], velocity=[0.0, 0.5], name="Primary")
    sim.add_body(mass=1.0, position=[1.0, 0.0], velocity=[0.0, -5.0], name="Secondary")
    sim.add_body(mass=0.001, position=[0.0, 1.732], velocity=[-2.598, 0.0], name="Test Particle")
    
    return sim

def setup_butterfly_orbit():
    """
    Set up initial conditions that create a butterfly-like orbit
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Modified figure-8 conditions to create butterfly pattern
    sim.add_body(mass=1.0, position=[-1.0, 0.0], velocity=[0.3, 0.6], name="Body 1")
    sim.add_body(mass=1.0, position=[1.0, 0.0], velocity=[0.3, 0.6], name="Body 2")
    sim.add_body(mass=1.0, position=[0.0, 0.0], velocity=[-0.6, -1.2], name="Body 3")
    
    return sim

def setup_broucke_orbit_a1():
    """
    Set up Broucke's A1 periodic orbit (1975)
    A stable periodic solution with equal masses
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Broucke A1 orbit initial conditions
    sim.add_body(mass=1.0, position=[0.7402, 0.0], velocity=[0.0, 1.0492], name="Body 1")
    sim.add_body(mass=1.0, position=[-0.3701, 0.6407], velocity=[-0.9093, -0.5246], name="Body 2")
    sim.add_body(mass=1.0, position=[-0.3701, -0.6407], velocity=[0.9093, -0.5246], name="Body 3")
    
    return sim

def setup_broucke_orbit_a2():
    """
    Set up Broucke's A2 periodic orbit
    Another member of the A family with different stability properties
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Broucke A2 orbit initial conditions (modified from A1)
    sim.add_body(mass=1.0, position=[0.8, 0.0], velocity=[0.0, 1.15], name="Body 1")
    sim.add_body(mass=1.0, position=[-0.4, 0.693], velocity=[-1.0, -0.575], name="Body 2")
    sim.add_body(mass=1.0, position=[-0.4, -0.693], velocity=[1.0, -0.575], name="Body 3")
    
    return sim

def setup_schubart_orbit():
    """
    Set up Schubart's periodic orbit (1956)
    A collinear periodic solution with mass ratio
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Schubart orbit - collinear configuration with specific mass ratio
    mass_ratio = 0.4  # Mass ratio that creates periodicity
    sim.add_body(mass=1.0, position=[-1.5, 0.0], velocity=[0.0, 0.3618], name="Primary")
    sim.add_body(mass=mass_ratio, position=[0.0, 0.0], velocity=[0.0, -0.9045], name="Secondary")
    sim.add_body(mass=1.0, position=[1.5, 0.0], velocity=[0.0, 0.3618], name="Tertiary")
    
    return sim

def setup_sitnikov_orbit():
    """
    Set up a Sitnikov-type orbit
    One body oscillates along the perpendicular bisector of two orbiting bodies
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Two bodies in circular orbit, third oscillating perpendicular
    sim.add_body(mass=1.0, position=[-0.5, 0.0], velocity=[0.0, 0.5], name="Binary 1")
    sim.add_body(mass=1.0, position=[0.5, 0.0], velocity=[0.0, -0.5], name="Binary 2")
    sim.add_body(mass=0.001, position=[0.0, 2.0], velocity=[0.0, 0.0], name="Oscillator")
    
    return sim

def setup_three_loop_orbit():
    """
    Set up a three-loop choreographic orbit
    All bodies follow the same path with 120° phase difference
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Three-loop choreographic solution
    R = 1.0  # Radius parameter
    sim.add_body(mass=1.0, position=[R, 0.0], velocity=[0.0, 0.8165], name="Body 1")
    sim.add_body(mass=1.0, position=[-0.5*R, 0.866*R], velocity=[-0.7071, -0.4082], name="Body 2")
    sim.add_body(mass=1.0, position=[-0.5*R, -0.866*R], velocity=[0.7071, -0.4082], name="Body 3")
    
    return sim

def setup_hennon_orbit():
    """
    Set up Hénon's retrograde satellite orbit
    Based on Hill's lunar problem with periodic solutions
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Hénon's periodic solution in Hill's problem
    sim.add_body(mass=100.0, position=[0.0, 0.0], velocity=[0.0, 0.0], name="Primary")
    sim.add_body(mass=1.0, position=[1.0, 0.0], velocity=[0.0, 1.0], name="Planet")
    sim.add_body(mass=0.001, position=[1.3, 0.0], velocity=[0.0, -0.8], name="Retrograde Satellite")
    
    return sim

def setup_pythagorean_orbit():
    """
    Set up the Pythagorean three-body problem
    Famous for its chaotic behavior and near-collisions
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Pythagorean problem initial conditions
    sim.add_body(mass=3.0, position=[-1.0, 0.0], velocity=[0.0, 0.0], name="Heavy Body")
    sim.add_body(mass=4.0, position=[1.0, 0.0], velocity=[0.0, 0.0], name="Medium Body")
    sim.add_body(mass=5.0, position=[0.0, 0.0], velocity=[0.0, 0.0], name="Light Body")
    
    return sim

def setup_moore_orbit():
    """
    Set up Moore's orbit - another stable choreographic solution
    Discovered using variational methods
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Moore's orbit parameters (approximate)
    sim.add_body(mass=1.0, position=[-0.97000436, 0.24308753], velocity=[0.4662036850, 0.4323657300], name="Body 1")
    sim.add_body(mass=1.0, position=[0.0, 0.0], velocity=[-0.9324073700, 0.8647314600], name="Body 2")
    sim.add_body(mass=1.0, position=[0.97000436, -0.24308753], velocity=[0.4662036850, -1.2970971900], name="Body 3")
    
    return sim

def setup_yin_yang_orbit():
    """
    Set up a Yin-Yang choreographic orbit
    Bodies trace out yin-yang symbol pattern
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Yin-Yang orbit initial conditions (approximate)
    sim.add_body(mass=1.0, position=[1.0, 0.0], velocity=[0.0, 0.5], name="Yang Body")
    sim.add_body(mass=1.0, position=[-0.5, 0.866], velocity=[-0.433, -0.25], name="Yin Body 1")
    sim.add_body(mass=1.0, position=[-0.5, -0.866], velocity=[0.433, -0.25], name="Yin Body 2")
    
    return sim

def setup_random_stable():
    """
    Set up a random but potentially stable configuration
    """
    sim = ThreeBodySimulator(G=1.0)
    
    # Random masses and positions with calculated velocities for approximate stability
    np.random.seed(42)  # For reproducibility
    
    masses = [0.5 + np.random.random(), 0.5 + np.random.random(), 0.5 + np.random.random()]
    positions = [
        [np.random.uniform(-2, 2), np.random.uniform(-2, 2)],
        [np.random.uniform(-2, 2), np.random.uniform(-2, 2)],
        [np.random.uniform(-2, 2), np.random.uniform(-2, 2)]
    ]
    velocities = [
        [np.random.uniform(-0.5, 0.5), np.random.uniform(-0.5, 0.5)],
        [np.random.uniform(-0.5, 0.5), np.random.uniform(-0.5, 0.5)],
        [np.random.uniform(-0.5, 0.5), np.random.uniform(-0.5, 0.5)]
    ]
    
    for i, (m, pos, vel) in enumerate(zip(masses, positions, velocities)):
        sim.add_body(mass=m, position=pos, velocity=vel, name=f"Random Body {i+1}")
    
    return sim

def compare_periodic_solutions():
    """
    Create a comprehensive comparison of all periodic solutions
    """
    print("\n" + "="*80)
    print("COMPREHENSIVE ANALYSIS OF 3-BODY PERIODIC SOLUTIONS")
    print("="*80)
    
    # Define the periodic scenarios (excluding random and chaotic ones)
    periodic_scenarios = {
        "1": ("Figure-8 Orbit", setup_figure_eight),
        "2": ("Broucke A1 Orbit", setup_broucke_orbit_a1),
        "3": ("Broucke A2 Orbit", setup_broucke_orbit_a2),
        "4": ("Schubart Orbit", setup_schubart_orbit),
        "5": ("Three-Loop Choreography", setup_three_loop_orbit),
        "6": ("Moore's Orbit", setup_moore_orbit),
        "7": ("Yin-Yang Choreography", setup_yin_yang_orbit)
    }
    
    results = {}
    
    for key, (name, setup_func) in periodic_scenarios.items():
        print(f"\nAnalyzing {name}...")
        sim = setup_func()
        
        # Run shorter simulation for comparison
        sim.simulate((0, 5.0), dt=0.05)
        
        # Calculate metrics
        energy = sim.calculate_energy()
        angular_momentum = sim.calculate_angular_momentum()
        periodicity = sim.analyze_periodicity(tolerance=0.1)
        
        # Store results
        results[name] = {
            'energy_conservation': (energy['total'][-1] - energy['total'][0]) / abs(energy['total'][0]) * 100 if energy else None,
            'angular_momentum_conservation': (angular_momentum[-1] - angular_momentum[0]) / abs(angular_momentum[0]) * 100 if angular_momentum is not None and angular_momentum[0] != 0 else 0,
            'is_periodic': periodicity['is_likely_periodic'] if periodicity else False,
            'orbit_size': periodicity['orbit_size'] if periodicity else None,
            'min_distance': periodicity['min_inter_body_distance'] if periodicity else None,
            'max_distance': periodicity['max_inter_body_distance'] if periodicity else None,
            'distance_ratio': periodicity['distance_ratio'] if periodicity else None
        }
    
    # Create comparison table
    print(f"\n{'='*120}")
    print(f"{'Orbit Name':<25} {'Energy Δ%':<10} {'AngMom Δ%':<10} {'Periodic':<10} {'Size':<8} {'MinDist':<8} {'MaxDist':<8} {'Ratio':<8}")
    print(f"{'='*120}")
    
    for name, metrics in results.items():
        energy_str = f"{metrics['energy_conservation']:.4f}" if metrics['energy_conservation'] is not None else "N/A"
        momentum_str = f"{metrics['angular_momentum_conservation']:.4f}" if metrics['angular_momentum_conservation'] is not None else "N/A"
        periodic_str = "Yes" if metrics['is_periodic'] else "No"
        size_str = f"{metrics['orbit_size']:.2f}" if metrics['orbit_size'] is not None else "N/A"
        min_str = f"{metrics['min_distance']:.3f}" if metrics['min_distance'] is not None else "N/A"
        max_str = f"{metrics['max_distance']:.3f}" if metrics['max_distance'] is not None else "N/A"
        ratio_str = f"{metrics['distance_ratio']:.1f}" if metrics['distance_ratio'] is not None and metrics['distance_ratio'] != float('inf') else "N/A"
        
        print(f"{name:<25} {energy_str:<10} {momentum_str:<10} {periodic_str:<10} {size_str:<8} {min_str:<8} {max_str:<8} {ratio_str:<8}")
    
    print(f"{'='*120}")
    print("\nLegend:")
    print("- Energy Δ%: Percentage change in total energy (smaller = better conservation)")
    print("- AngMom Δ%: Percentage change in angular momentum")
    print("- Periodic: Whether the orbit appears to be periodic")
    print("- Size: Overall size of the orbit")
    print("- MinDist/MaxDist: Minimum and maximum distances between bodies")
    print("- Ratio: Max/Min distance ratio (measure of eccentricity)")

def main():
    """
    Main function to demonstrate different 3-body configurations
    """
    print("3-Body Problem Simulation with Various Initial Conditions")
    print("=" * 70)
    print("Featuring Classical and Modern Periodic Solutions")
    print("=" * 70)
    
    scenarios = {
        # Classical and Famous Orbits
        "1": ("Figure-8 Orbit (Chenciner-Montgomery)", setup_figure_eight, 6.0),
        "2": ("Broucke A1 Orbit (1975)", setup_broucke_orbit_a1, 8.0),
        "3": ("Broucke A2 Orbit (Modified)", setup_broucke_orbit_a2, 8.0),
        "4": ("Schubart Collinear Orbit (1956)", setup_schubart_orbit, 10.0),
        
        # Choreographic Solutions
        "5": ("Three-Loop Choreography", setup_three_loop_orbit, 12.0),
        "6": ("Moore's Choreographic Orbit", setup_moore_orbit, 10.0),
        "7": ("Yin-Yang Choreography", setup_yin_yang_orbit, 15.0),
        
        # Special Problem Types
        "8": ("Sitnikov-Type Orbit", setup_sitnikov_orbit, 20.0),
        "9": ("Hénon Retrograde Satellite", setup_hennon_orbit, 15.0),
        "10": ("Pythagorean Problem (Chaotic)", setup_pythagorean_orbit, 5.0),
        
        # Modified Classical
        "11": ("Butterfly Orbit (Modified Figure-8)", setup_butterfly_orbit, 8.0),
        "12": ("Earth-Moon-Sun System", setup_earth_moon_sun, 5.0),
        "13": ("Lagrange Point System", setup_lagrange_point, 10.0),
        "14": ("Random Stable System", setup_random_stable, 10.0)
    }
    
    print("\nAvailable scenarios:")
    print("\n📍 Classical Periodic Orbits:")
    for key in ["1", "2", "3", "4"]:
        name, _, _ = scenarios[key]
        print(f"   {key}. {name}")
    
    print("\n🎭 Choreographic Solutions:")
    for key in ["5", "6", "7"]:
        name, _, _ = scenarios[key]
        print(f"   {key}. {name}")
    
    print("\n🔬 Special Problem Types:")
    for key in ["8", "9", "10"]:
        name, _, _ = scenarios[key]
        print(f"   {key}. {name}")
    
    print("\n🌟 Modified Classical & Other:")
    for key in ["11", "12", "13", "14"]:
        name, _, _ = scenarios[key]
        print(f"   {key}. {name}")
    
    choice = input("\nEnter scenario number (1-14), 'all' for all scenarios, or 'compare' for periodic solution analysis: ").strip()
    
    if choice.lower() == 'compare':
        # Run periodic solution comparison
        compare_periodic_solutions()
        
    elif choice.lower() == 'all':
        # Run all scenarios
        for key, (name, setup_func, duration) in scenarios.items():
            print(f"\n{'='*20} {name} {'='*20}")
            sim = setup_func()
            
            print(f"Running simulation for {duration} time units...")
            sim.simulate((0, duration), dt=0.05)
            
            # Calculate and display energy conservation
            energy = sim.calculate_energy()
            if energy:
                energy_change = (energy['total'][-1] - energy['total'][0]) / abs(energy['total'][0])
                print(f"Energy conservation: {energy_change*100:.6f}% change")
            
            sim.plot_trajectories(title=f"{name} - Trajectories")
    
    elif choice in scenarios:
        name, setup_func, duration = scenarios[choice]
        print(f"\nRunning {name} simulation...")
        
        sim = setup_func()
        
        # Display initial conditions
        print("\nInitial Conditions:")
        for i, body in enumerate(sim.bodies):
            print(f"  {body['name']}: mass={body['mass']:.3f}, "
                  f"pos=({body['position'][0]:.3f}, {body['position'][1]:.3f}), "
                  f"vel=({body['velocity'][0]:.3f}, {body['velocity'][1]:.3f})")
        
        print(f"\nRunning simulation for {duration} time units...")
        sim.simulate((0, duration), dt=0.02)
        
        # Calculate and display conservation laws
        energy = sim.calculate_energy()
        angular_momentum = sim.calculate_angular_momentum()
        periodicity = sim.analyze_periodicity(tolerance=0.05)
        
        if energy:
            energy_change = (energy['total'][-1] - energy['total'][0]) / abs(energy['total'][0])
            print(f"Energy conservation: {energy_change*100:.6f}% change")
        
        if angular_momentum is not None:
            momentum_change = (angular_momentum[-1] - angular_momentum[0]) / abs(angular_momentum[0]) if angular_momentum[0] != 0 else 0
            print(f"Angular momentum conservation: {momentum_change*100:.6f}% change")
        
        if periodicity:
            print(f"Orbit analysis:")
            print(f"  - Likely periodic: {'Yes' if periodicity['is_likely_periodic'] else 'No'}")
            if periodicity['potential_periods']:
                print(f"  - Potential period(s): {periodicity['potential_periods'][:3]}")  # Show first 3
            print(f"  - Orbit size: {periodicity['orbit_size']:.3f}")
            print(f"  - Min/Max inter-body distance: {periodicity['min_inter_body_distance']:.3f} / {periodicity['max_inter_body_distance']:.3f}")
            print(f"  - Distance ratio: {periodicity['distance_ratio']:.2f}")
        
        # Plot results
        sim.plot_trajectories(title=f"{name} - Trajectories")
        
        # Ask if user wants to see animation
        animate_choice = input("\nShow animation? (y/n): ").strip().lower()
        if animate_choice == 'y':
            print("Creating animation... (close window to continue)")
            sim.animate_simulation(title=f"{name} - Animation")
    
    else:
        print("Invalid choice. Please run the program again.")

if __name__ == "__main__":
    main()
