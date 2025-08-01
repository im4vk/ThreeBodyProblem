# 3-Body Problem: Periodic Solutions Simulator

A comprehensive simulation of the gravitational three-body problem featuring classical and modern periodic solutions discovered by mathematicians and astronomers.

## Overview

The three-body problem asks for the motion of three celestial bodies under their mutual gravitational attraction. While the general solution is chaotic and non-integrable, there exist special initial conditions that produce periodic orbits. This simulator implements many famous periodic solutions discovered over the past century.

## Features

- **14 different initial condition scenarios**
- **Real-time energy and angular momentum conservation analysis**
- **Periodicity detection and orbital analysis**
- **Interactive plotting with trajectory visualization**
- **Animated simulations**
- **Comparative analysis of periodic solutions**

## Implemented Periodic Solutions

### 📍 Classical Periodic Orbits

1. **Figure-8 Orbit (Chenciner-Montgomery, 2000)**
   - Three equal masses following a figure-8 path
   - One of the most famous modern discoveries
   - Period ≈ 6.32 time units

2. **Broucke A1 Orbit (1975)**
   - Stable periodic solution with equal masses
   - Part of Broucke's systematic classification
   - Triangular-like configuration

3. **Broucke A2 Orbit (Modified)**
   - Variant of the A1 family
   - Different stability characteristics
   - Larger orbital radius

4. **Schubart Collinear Orbit (1956)**
   - Collinear periodic solution
   - Specific mass ratio creates periodicity
   - Bodies remain on a line

### 🎭 Choreographic Solutions

5. **Three-Loop Choreographic Orbit**
   - All bodies follow the same path
   - 120° phase difference between bodies
   - Creates beautiful symmetric patterns

6. **Moore's Choreographic Orbit**
   - Discovered using variational methods
   - Complex non-planar motion
   - Highly stable configuration

7. **Yin-Yang Choreography**
   - Bodies trace yin-yang symbol pattern
   - Demonstrates rotational symmetry
   - Modern discovery using computer methods

### 🔬 Special Problem Types

8. **Sitnikov-Type Orbit**
   - Two bodies in circular orbit
   - Third body oscillates perpendicular
   - Classic example of restricted problem

9. **Hénon Retrograde Satellite**
   - Based on Hill's lunar problem
   - Retrograde motion around primary
   - Important for asteroid dynamics

10. **Pythagorean Problem (Chaotic)**
    - Masses in 3:4:5 ratio
    - Famous for chaotic behavior
    - Near-collisions and escape

### 🌟 Modified Classical & Other

11. **Butterfly Orbit (Modified Figure-8)**
12. **Earth-Moon-Sun System**
13. **Lagrange Point System**
14. **Random Stable System**

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install numpy matplotlib scipy
   ```

2. **Run the simulation:**
   ```bash
   python3 main.py
   ```

## Usage

### Interactive Menu
The program presents an interactive menu with options:
- **Individual scenarios (1-14)**: Run specific periodic solutions
- **'all'**: Run all scenarios sequentially
- **'compare'**: Comprehensive analysis of periodic solutions

### Example Session
```
3-Body Problem Simulation with Various Initial Conditions
======================================================================
Featuring Classical and Modern Periodic Solutions
======================================================================

Available scenarios:

📍 Classical Periodic Orbits:
   1. Figure-8 Orbit (Chenciner-Montgomery)
   2. Broucke A1 Orbit (1975)
   3. Broucke A2 Orbit (Modified)
   4. Schubart Collinear Orbit (1956)

🎭 Choreographic Solutions:
   5. Three-Loop Choreography
   6. Moore's Choreographic Orbit
   7. Yin-Yang Choreography

🔬 Special Problem Types:
   8. Sitnikov-Type Orbit
   9. Hénon Retrograde Satellite
   10. Pythagorean Problem (Chaotic)

🌟 Modified Classical & Other:
   11. Butterfly Orbit (Modified Figure-8)
   12. Earth-Moon-Sun System
   13. Lagrange Point System
   14. Random Stable System

Enter scenario number (1-14), 'all' for all scenarios, or 'compare' for periodic solution analysis: 1
```

### Output Analysis
For each simulation, the program provides:
- **Initial conditions** (masses, positions, velocities)
- **Energy conservation** (percentage change)
- **Angular momentum conservation**
- **Periodicity analysis**
- **Orbital characteristics** (size, distances, ratios)

## Physical Principles

### Conservation Laws
- **Energy Conservation**: Total energy should remain constant
- **Angular Momentum Conservation**: In absence of external torques
- **Center of Mass**: Remains stationary or moves uniformly

### Numerical Methods
- **Integration**: Runge-Kutta 4th/5th order (RK45)
- **Adaptive timestep**: Automatic error control
- **High precision**: 1e-8 relative tolerance

## Mathematical Background

The three-body problem is governed by Newton's law of gravitation:

```
F_ij = G * m_i * m_j * (r_j - r_i) / |r_j - r_i|³
```

The system of differential equations:
```
d²r_i/dt² = Σ(j≠i) G * m_j * (r_j - r_i) / |r_j - r_i|³
```

### Dimensionless Units
The simulation uses normalized units where:
- G = 1 (gravitational constant)
- Time unit = √(r³/GM) where r and M are characteristic scales
- Distance unit = characteristic separation
- Mass unit = characteristic mass

## Historical Context

### Timeline of Discoveries
- **1687**: Newton formulates the three-body problem
- **1892**: Poincaré proves non-integrability
- **1956**: Schubart discovers collinear periodic orbit
- **1975**: Broucke classifies periodic orbit families
- **2000**: Chenciner & Montgomery discover figure-8 orbit
- **2013**: Šuvakov & Dmitrašinović find 13 new choreographies

### Significance
Periodic solutions are crucial for:
- **Celestial mechanics**: Understanding asteroid and comet motion
- **Spacecraft trajectories**: Utilizing natural dynamics
- **Mathematical physics**: Testing numerical methods
- **Chaos theory**: Islands of stability in chaotic seas

## References

1. Chenciner, A. & Montgomery, R. (2000). "A remarkable periodic solution of the three-body problem in the case of equal masses." *Annals of Mathematics*, 152(3), 881-901.

2. Broucke, R. (1975). "On the isosceles triangle configuration in the planar general three-body problem." *Astronomy and Astrophysics*, 41, 335-341.

3. Šuvakov, M. & Dmitrašinović, V. (2013). "Three classes of Newtonian three-body planar periodic orbits." *Physical Review Letters*, 110(11), 114301.

4. Marchal, C. (1990). "The three-body problem." *Elsevier*.

## Contributing

This simulation can be extended with:
- Additional periodic solutions from recent literature
- 3D visualizations
- Stability analysis (Floquet multipliers)
- Bifurcation diagrams
- Machine learning for orbit discovery

## License

Educational use - implements published research results in celestial mechanics.
