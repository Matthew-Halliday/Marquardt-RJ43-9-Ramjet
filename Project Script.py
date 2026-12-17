# Import numerical, plotting and root-finding libraries.
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq


# Constants
# Specific heat ratio, molecular weight, gas constant and specific heat of air.
gamma = 1.4
molecular_weight = 28.97  # g/mol for air
R = 8314 / molecular_weight  # J/(kg·K)
cp = 1005  # J/(kg·K) for air


# Isentropic functions
# Isentropic relations for a calorically perfect gas.
# Subscript 0 denotes a stagnation property; a star denotes a critical reference state.
def c(T):
    """Calculate the speed of sound at temperature T (in Kelvin)."""
    return np.sqrt(gamma * R * T)

def T0_T (M):
    """Calculate the total temperature ratio T0/T for a given Mach number M."""
    return 1 + (gamma - 1) / 2 * M**2

def P0_P(M):
    """Calculate the total pressure ratio P0/P for a given Mach number M."""
    return (1 + (gamma - 1) / 2 * M**2) ** (gamma / (gamma - 1))

def rho0_rho(M):
    """Calculate the total density ratio rho0/rho for a given Mach number M."""
    return (1 + (gamma - 1) / 2 * M**2) ** (1 / (gamma - 1))

def A_Astar(M):
    """Calculate the area ratio A/A* for a given Mach number M."""
    # Separate the area-Mach expression into its base and exponent.
    term1 = (2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * M**2)
    exponent = (gamma + 1) / (2 * (gamma - 1))
    return (1 / M) * term1 ** exponent

def mdot_A(M, P0, T0):
    """Calculate the mass flow rate per unit area (mdot/A) for a given Mach number M, total pressure P0, and total temperature T0."""
    return (P0 / np.sqrt(T0)) * np.sqrt(gamma / R) * M * (1 + (gamma - 1) / 2 * M**2) ** (-(gamma + 1) / (2 * (gamma - 1)))


# Normal Shock Functions
# Normal shock relations: x denotes the upstream state and y the downstream state.
def My(Mx):
    """Calculate the downstream Mach number My after a normal shock given upstream Mach number Mx."""
