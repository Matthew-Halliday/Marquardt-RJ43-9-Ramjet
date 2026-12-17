"""Nested geometry sweep for Project Script.py (keep both files together).

Run: python Geometry_Optimization.py
Requires the same packages as the original project: numpy, scipy, matplotlib.
"""
from pathlib import Path
import contextlib
import importlib.util
import io
import csv
import math

import numpy as np
from scipy.optimize import brentq

# ------------------------ User settings ------------------------
TARGET_THRUST = 53000.0         # N;
CHAMBER_STEP = 0.025            # m
SHOCK_STEP = 0.005              # m (local diameter, not axial distance)
THRUST_TOL = 0.1                # N; maximum accepted error
# ---------------------------------------------------------------

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Project Script.py"

# Import the existing script despite the space in its filename.
# The source runs and prints a default simulation on import; hide that print.
spec = importlib.util.spec_from_file_location("project_model", SOURCE)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot import {SOURCE}")
model = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(model)

A_STAR1 = model.A_inlet / model.A_Astar(model.M_design)
D_STAR1 = math.sqrt(4 * A_STAR1 / math.pi)
D_CHAMBER_MAX = 3 * model.D_inlet
M5 = 1 / math.sqrt(model.gamma)  # keep original fixed Rayleigh exit Mach


def inclusive_grid(start, stop, step):
    """Regular increments starting at start; include stop as a final endpoint."""
    if step <= 0 or stop < start:
        raise ValueError("Invalid grid bounds or step size")
    grid = start + step * np.arange(int(math.floor((stop-start)/step)) + 1)
    if math.isclose(float(grid[-1]), stop, rel_tol=0, abs_tol=1e-12):
        grid[-1] = stop
    else:
        grid = np.append(grid, stop)
    return grid


def evaluate(D_combustion, D_shock):
    """Return model results, or None if the requested flow is infeasible."""
    D_combustion, D_shock = float(D_combustion), float(D_shock)
    if D_shock < D_STAR1 - 1e-12 or D_shock > D_combustion + 1e-12:
        return None
    A_shock = max(A_STAR1, math.pi * D_shock**2 / 4)
    A4 = math.pi * D_combustion**2 / 4

    # State 2: supersonic branch (M=1 is the limiting throat case).
    M2 = model.find_mach(model.A_Astar, A_shock / A_STAR1)[1]
    if M2 is None:
        return None
    M3 = model.My(M2)
    A_star3 = A_STAR1 / model.Astarx_Astary(M2)

    # State 4: subsonic branch, with positive heat addition to state 5.
    ratio = A4 / A_star3
    if ratio < 1 - 1e-12:
        return None
    M4 = model.find_mach(model.A_Astar, max(1.0, ratio))[0]
    if M4 is None or M4 >= M5:
        return None

    # Check that the pressure-matched exit has a supersonic solution.
    P01 = model.Pamb * model.P0_P(model.M_design)
    P04 = P01 * model.P0y_P0x(M2)
    P05 = P04 * model.P02_P01(M4, M5)
    if P05 / model.Pamb <= model.P0_P(1.0):
        return None
    M6 = model.find_mach(model.P0_P, P05 / model.Pamb)[1]
    if M6 is None or M6 <= 1:
        return None

    # Run the original model unchanged for thrust and fuel consumption.
    result = model.simulate_flow(D_combustion=D_combustion, A_shock=A_shock)
    if not all(np.isfinite(v) for v in result.values()):
        return None
    if result["Fuel Mass Flow Rate"] <= 0:
        return None

    # Original A6 is dimensionless (A6/A*6). Recover the physical area.
    A_star5 = A4 / model.A_Astar(M5)
    A6 = A_star5 * model.A_Astar(M6)
    result = dict(result)
    result["Exit Diameter"] = math.sqrt(4 * A6 / math.pi)
    result.update({
        "Combustion Diameter": D_combustion,
        "Shock Diameter": D_shock,
        "Shock Area": A_shock,
        "M2": float(M2), "M3": float(M3), "M4": float(M4),
        "M5": M5, "M6": float(M6),
        "Exit Area": A6,
        "Second Throat Diameter": math.sqrt(4 * A_star5 / math.pi),
        "Thrust Error": float(result["Thrust"] - TARGET_THRUST),
        "Total Mass Flow Rate": float(model.mdot1 + result["Fuel Mass Flow Rate"]),
    })
    return result


def optimize():
    candidates = []
    n_tested = n_valid = 0
    chamber_grid = inclusive_grid(D_STAR1, D_CHAMBER_MAX, CHAMBER_STEP)

    # Outer loop: combustion chamber diameter.
    for D_combustion in chamber_grid:
        previous = None
        chamber_candidates = []

        def add_candidate(result):
            if result is None or abs(result["Thrust Error"]) > THRUST_TOL:
                return
            # Avoid duplicate roots when a sampled point also lies on the target.
            if not any(abs(result["Shock Diameter"] - r["Shock Diameter"]) < 1e-6
                       for r in chamber_candidates):
                chamber_candidates.append(result)

        def residual(D_shock):
            result = evaluate(D_combustion, D_shock)
            if result is None:
                raise ValueError("Infeasible flow inside root bracket")
            return result["Thrust Error"]

        # Inner loop: local shock diameter, from inlet throat to chamber.
        for D_shock in inclusive_grid(D_STAR1, float(D_combustion), SHOCK_STEP):
            n_tested += 1
            result = evaluate(D_combustion, D_shock)
            if result is None:
                previous = None  # do not bracket across infeasible grid points
                continue
            n_valid += 1
            error = result["Thrust Error"]
            if abs(error) < 1e-8:
                add_candidate(result)
            if previous is not None:
                d_prev, e_prev = previous
                if e_prev * error < 0:
                    # Refine the local shock diameter to meet the thrust target.
                    root = brentq(residual, d_prev, float(D_shock), xtol=1e-12)
                    add_candidate(evaluate(D_combustion, root))
            previous = (float(D_shock), error)

        candidates.extend(chamber_candidates)

    candidates.sort(key=lambda r: r["Fuel Mass Flow Rate"])
    return candidates, len(chamber_grid), n_tested, n_valid


def main():
    candidates, n_chambers, n_tested, n_valid = optimize()
    print(f"Target thrust: {TARGET_THRUST/1000:.3f} kN")
    print(f"Throat diameter: {D_STAR1:.8f} m")
    print(f"Combustion diameters: {n_chambers}")
    print(f"Grid geometries tested: {n_tested}; feasible: {n_valid}")
    print(f"Target-thrust candidates found: {len(candidates)}")
    output = HERE / "optimization_candidates.csv"
    if not candidates:
        print("No target-thrust candidates found. Try a finer grid or check assumptions.")
        return
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)

    best = candidates[0]
    print("\nBEST GEOMETRY (minimum fuel mass flow):")
    for name, unit in [
        ("Combustion Diameter", "m"), ("Shock Diameter", "m"),
        ("Shock Area", "m^2"), ("Thrust", "N"), ("Thrust Error", "N"),
        ("Fuel Mass Flow Rate", "kg/s"), ("Total Mass Flow Rate", "kg/s"),
        ("Second Throat Diameter", "m"), ("Exit Diameter", "m"),
        ("Combustion Chamber Temperature", "K (stagnation)"),
        ("Combustion Chamber Pressure", "Pa (stagnation)"),
        ("M2", ""), ("M3", ""), ("M4", ""), ("M5", ""), ("M6", ""),
    ]:
        print(f"  {name:32s} {best[name]:.8f} {unit}")
    print(f"\nAll target-thrust candidates, sorted by fuel flow: {output}")
    print("Note: fixed-gamma, ideal Rayleigh model; fuel addition is neglected in")
    print("the internal flow relations but included in exit momentum, as in source.")


if __name__ == "__main__":
    main()
