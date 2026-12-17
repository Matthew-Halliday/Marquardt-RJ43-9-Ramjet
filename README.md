# Marquardt RJ43-9 Ramjet – Geometry Optimization

**McGill University | MECH 430 – Fluid Dynamics 2**

## Project Overview

This repository contains a Python-based compressible-flow model and geometry optimization study developed for the MECH 430 semester project. The project applies the isentropic flow, normal shock and Rayleigh flow relations covered in the course to an idealized ramjet engine.

The objective is to investigate how changes in combustion chamber diameter and the local cross-sectional diameter at the normal shock affect engine performance, and to identify the lowest fuel mass flow rate among the evaluated geometries that satisfy the specified thrust requirement.

## Methodology

The project divides the flow through the engine into six states:

| State | Description |
| --- | --- |
| 1 | Supersonic inlet at the specified flight conditions |
| 2 | Flow immediately upstream of the normal shock |
| 3 | Subsonic flow immediately downstream of the normal shock |
| 4 | Combustion chamber inlet |
| 5 | Combustion chamber outlet following Rayleigh heat addition |
| 6 | Nozzle exit, with the exit static pressure matched to ambient pressure |

The model uses idealized one-dimensional compressible-flow relations to represent the changes between states. The geometry optimization script performs a nested parameter sweep, checks flow feasibility, refines candidates against the specified thrust target using SciPy's root-finding routines, and ranks the accepted candidates by fuel mass flow rate.

The reported shock diameter refers to the local cross-sectional diameter at the shock, not its axial position in the engine.

## Repository Structure

```text
Marquardt-RJ43-9-Ramjet/
├── Project Script.py             # Compressible-flow model
├── Geometry_Optimization.py      # Geometry sweep and candidate ranking
├── optimization_candidates.csv   # Previously generated optimization results
└── README.md                     # Project documentation
```

## Requirements

The project uses Python 3 and the following external libraries:

- NumPy – numerical calculations
- SciPy – numerical root finding
- Matplotlib – imported by the flow model

Install the dependencies with:

```bash
python -m pip install numpy scipy matplotlib
```

## Running the Project

Keep both Python scripts in the same directory and open a terminal in the repository folder.

**Note:** The current repository archive contains an incomplete copy of `Project Script.py`. Restore the complete original flow model before running either of the following commands. The optimization script depends on functions and variables that are absent from the archived copy.

To run the standalone flow model:

```bash
python "Project Script.py"
```

To run the geometry optimization:

```bash
python Geometry_Optimization.py
```

With the complete model available, the optimization script is intended to display a summary of the evaluated geometries and write the accepted candidates to `optimization_candidates.csv` in the repository directory. A successful run with accepted candidates overwrites the existing CSV file.

## Results

The included `optimization_candidates.csv` contains 76 previously generated candidate geometries, sorted in ascending order of fuel mass flow rate. The first row represents the lowest reported fuel consumption among those candidates.

The results include:

- Thrust and thrust error
- Fuel and total mass flow rates
- Combustion chamber and local shock diameters
- Shock and exit cross-sectional areas
- Second throat and exit diameters
- Combustion chamber stagnation temperature and pressure
- Mach numbers at states 2 through 6

The included results have not been independently reproduced from the current repository archive because the underlying flow model is incomplete.

## Assumptions and Limitations

- Steady, one-dimensional compressible flow with constant gas properties.
- Isentropic flow through the idealized inlet and nozzle sections.
- A normal shock represents the transition from supersonic to subsonic flow.
- Combustion is approximated using constant-area Rayleigh flow rather than detailed chemical kinetics.
- Fuel mass addition is neglected in the internal flow relations but included in the exit momentum calculation, as noted in the optimization script.
- The reported optimum is limited to the evaluated geometries and the assumptions of the model; it is not proof of a global optimum or a validated physical engine design.

This repository is intended as an academic study of compressible-flow theory and numerical optimization, not a validated representation of the original Marquardt engine.
