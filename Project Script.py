import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq


# Constants
gamma = 1.4
molecular_weight = 28.97  # g/mol for air
R = 8314 / molecular_weight  # J/(kg·K)
cp = 1005  # J/(kg·K) for air


# Isentropic functions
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
    term1 = (2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * M**2)
    exponent = (gamma + 1) / (2 * (gamma - 1))
    return (1 / M) * term1 ** exponent

def mdot_A(M, P0, T0):
    """Calculate the mass flow rate per unit area (mdot/A) for a given Mach number M, total pressure P0, and total temperature T0."""
    return (P0 / np.sqrt(T0)) * np.sqrt(gamma / R) * M * (1 + (gamma - 1) / 2 * M**2) ** (-(gamma + 1) / (2 * (gamma - 1)))


# Normal Shock Functions
def My(Mx):
    """Calculate the downstream Mach number My after a normal shock given upstream Mach number Mx."""
    return np.sqrt((1 + ((gamma - 1) / 2) * Mx**2) / (gamma * Mx**2 - (gamma - 1) / 2))

def Ty_Tx(Mx):
    """Calculate the temperature ratio Ty/Tx across a normal shock given upstream Mach number Mx."""
    return ((2 + (gamma - 1)*Mx**2) * (2*gamma*Mx**2 - (gamma - 1))) / ((gamma + 1)**2 * Mx**2)
def Py_Px(Mx):
    """Calculate the pressure ratio Py/Px across a normal shock given upstream Mach number Mx."""
    return ((2 * gamma * (Mx ** 2)) - (gamma - 1)) / (gamma + 1)

def rhoy_rhox(Mx):
    """Calculate the density ratio rhoy/rhox across a normal shock given upstream Mach number Mx."""
    return ((gamma + 1) * Mx**2) / ((gamma - 1) * Mx**2 + 2)

def Vx_Vy(Mx):
    """Calculate the velocity ratio Vx/Vy across a normal shock given upstream Mach number Mx."""
    return rhoy_rhox(Mx)


def P0y_P0x(Mx):
    a = (2*gamma*Mx**2 - (gamma-1)) / (gamma+1)
    b = ((gamma+1)*Mx**2) / (2+(gamma-1)*Mx**2)
    return a**(-1/(gamma-1)) * b**(gamma/(gamma-1))

def Astarx_Astary(Mx):
    return P0y_P0x(Mx)

# Rayleigh Flow Functions
def T2_T1(M1, M2):
    """Calculate the temperature ratio T2/T1 for Rayleigh flow given upstream Mach number M1 and downstream Mach number M2."""
    return ((M2 ** 2)*((1 + gamma * (M1 ** 2))**2)) / ((M1 ** 2)*((1 + gamma * (M2 ** 2))**2))

def P2_P1(M1, M2):
    """Calculate the pressure ratio P2/P1 for Rayleigh flow given upstream Mach number M1 and downstream Mach number M2."""
    return (1 + gamma * (M1 ** 2)) / (1 + gamma * (M2 ** 2))

def T02_T01(M1, M2):
    """Calculate the total temperature ratio T02/T01 for Rayleigh flow given upstream Mach number M1 and downstream Mach number M2."""
    return (((M2 ** 2)* (1 + ((gamma - 1) / 2)*(M2 ** 2))) / ((1 + gamma * (M2 ** 2))**2)) / (((M1 ** 2)* (1 + ((gamma - 1) / 2)*(M1 ** 2))) / ((1 + gamma * (M1 ** 2))**2))

def P02_P01(M1, M2):
    """Calculate the total pressure ratio P02/P01 for Rayleigh flow given upstream Mach number M1 and downstream Mach number M2."""
    return ((1 + gamma * (M1 ** 2)) / (1 + gamma * (M2 ** 2))) * ((1 + ((gamma - 1) / 2)*(M2 ** 2)) / (1 + ((gamma - 1) / 2)*(M1 ** 2)))**(gamma / (gamma - 1))

def T_Tstar(M):
    """Calculate the temperature ratio T/T* for Rayleigh flow given Mach number M."""
    return (((1 + gamma) ** 2)*(M ** 2)) / ((1 + gamma * (M ** 2)) ** 2)

def P_Pstar(M):
    """Calculate the pressure ratio P/P* for Rayleigh flow given Mach number M."""
    return (1 + gamma) / (1 + gamma *(M ** 2))

def V_Vstar(M):
    """Calculate the velocity ratio V/V* for Rayleigh flow given Mach number M."""
    return ((1 + gamma) * (M ** 2)) / (1 + gamma * (M ** 2))

def rhostar_rho(M):
    """Calculate the density ratio rho*/rho for Rayleigh flow given Mach number M."""
    return V_Vstar(M)

def T0_T0star(M):
    """Calculate the total temperature ratio T0/T0* for Rayleigh flow given Mach number M."""
    return (2 * (gamma + 1) * (M ** 2) * (1 +((gamma - 1) / 2)*(M ** 2))) / ((1 + gamma * (M ** 2)) ** 2)

def P0_P0star(M):
    """Calculate the total pressure ratio P0/P0* for Rayleigh flow given Mach number M."""
    return ((gamma + 1) / (1 + gamma * (M ** 2))) * (((2 * (1 + ((gamma - 1) / 2) * (M ** 2))) / (gamma + 1)) ** (gamma / (gamma - 1)))

# Find Mach from Ratio Function
def find_mach(func, target, M_min=1e-6, M_max=10, turning_points=()):
    f = lambda M: func(M) - target

    def solve(a, b):
        if a >= b:
            return None
        points = [a] + sorted(p for p in turning_points if a < p < b) + [b]
        roots = {brentq(f, x, y) for x, y in zip(points[:-1], points[1:])
                 if f(x) * f(y) <= 0}
        if len(roots) > 1:
            raise ValueError(f"Multiple solutions: {roots}")
        return next(iter(roots), None)

    return [solve(M_min, min(1, M_max)), solve(max(1, M_min), M_max)]

# Display the results for each state
def print_state_table(states):
    """Display previously calculated state properties in tabular form."""

    width = 15

    print("\n" + "=" * 115)
    print("STATE PROPERTIES".center(115))
    print("=" * 115)

    # Column headings
    print(f"{'Property':<25}", end="")

    for i in range(1, 7):
        print(f'{f"State {i}":>{width}}', end="")

    print()
    print("-" * 115)

    # Property values
    for property_name, values in states.items():
        print(f"{property_name:<25}", end="")

        for value in values:
            if value is None:
                print(f"{'—':>{width}}", end="")
            else:
                print(f"{value:>{width}.4f}", end="")

        print()

    print("=" * 115)


# Project Specifications
D_inlet = 0.89 #[m]
A_inlet = np.pi * (D_inlet / 2) ** 2  # [m^2]
M_design = 2.7
Altitude = 18000  # [m]
F_thrust = 53000 # [N]
q_fuel = 43000 * 1000 # [J / kg]
M_starting = 2.3


# Atmospheric properties at 18 km altitude (State 1)
Tamb = -56.5 + 273.15  # [K]
Pamb = 7.57 * 1000  # [Pa]
c1 = c(Tamb)  # [m/s]
rhoamb = Pamb / (R * Tamb)  # [kg/m^3]
V1 = M_design * c1  # [m/s]
mdot1 = rhoamb * A_inlet * V1  # [kg/s]


# Simulation
def simulate_flow(D_combustion=D_inlet, A_shock=A_inlet/A_Astar(M_design)):
    # Specify target mach in rayliegh section as mach 1/sqrtgamma

    # 1
    A_1 = np.pi * (D_inlet / 2) ** 2  # [m^2]
    M1 = M_design
    P1 = Pamb
    T1 = Tamb
    rho1 = rhoamb
    P01 = Pamb * P0_P(M1)  # [Pa]
    T01 = Tamb * T0_T(M1)  # [K]
    A_star1 = A_1 / A_Astar(M1)  # [m^2]

    # 2
    A2_Astar1 = A_shock / A_star1 # tweaking this
    M2 = find_mach(A_Astar, A2_Astar1)[1]
    P02 = P01
    T02 = T01
    P2 = P02 / P0_P(M2)
    T2 = T02 / T0_T(M2)
    A_star2 = A_star1

    # 3
    M3 = My(M2)
    P03 = P0y_P0x(M2) * P02
    T03 = T02
    P3 = Py_Px(M2) * P2
    T3 = Ty_Tx(M2) * T2
    A_star3 = A_star2 / Astarx_Astary(M2)

    # 4
    A_star4 = A_star3
    A4 = np.pi * (D_combustion / 2) ** 2
    A4_Astar4 = A4 / A_star4
    M4 = find_mach(A_Astar, A4_Astar4)[0]
    P04 = P03
    T04 = T03
    P4 = P04 / P0_P(M4)
    T4 = T04 / T0_T(M4)
    T0star = T04 / T0_T0star(M4)
    P0star = P04 / P0_P0star(M4)

    # 5
    M5 = 1 / np.sqrt(gamma)
    T05 = T0_T0star(M5) * T0star
    P05 = P0_P0star(M5) * P0star
    T5 = T05 / T0_T(M5)
    P5 = P05 / P0_P(M5)
    A5 = A4
    A_star5 = A5 / A_Astar(M5)
    q_air = cp * (T05 - T04)
    m_fuel = (q_air / q_fuel) * mdot1
    A_throat2 = A_star5
    D_throat2 = 2 * np.sqrt(A_throat2 / np.pi)

    # 6 
    T06 = T05
    P06 = P05
    P6 = Pamb
    M6 = find_mach(P0_P, P06/P6)[1]
    T6 = T06 / T0_T(M6)
    A_star6 = A_star5
    A6 = A_Astar(M6) * A_star6
    D6 = 2*np.sqrt(A6 / np.pi)
    mdot3 = mdot1 + m_fuel
    V6 = M6*c(T6)

    #Displaying the results in a table
    states = {
        "Mach Number": [M1, M2, M3, M4, M5, M6],

        "P [Pa]": [P1, P2, P3, P4, P5, P6],

        "P0 [Pa]": [P01, P02, P03, P04, P05, P06],

        "T [K]": [T1, T2, T3, T4, T5, T6],

        "T0 [K]": [T01, T02, T03, T04, T05, T06],
    }

    print_state_table(states)

    
    #Results
    F_thrust = mdot1*V6 - mdot1*V1
    return{'Thrust': F_thrust, 'Fuel Mass Flow Rate': m_fuel, 'Exit Diameter': D6, 'Combustion Chamber Temperature': T05, 'Combustion Chamber Pressure': P05, 'Exit Throat Diameter': D_throat2}



# results = simulate_flow(D_combustion=0.823851106623617, A_shock=0.209422001422582)
# print("\n" + "=" * 60)
# print("SIMULATION RESULTS".center(60))
# print("=" * 60)

# for key, value in results.items():
#     print(f"{key:<40} {value:>15.4f}")

# print("=" * 60)
# # print(results)


results = simulate_flow(D_combustion=0.82385, A_shock=0.20942)
print("\n" + "=" * 60)
print("SIMULATION RESULTS".center(60))
print("=" * 60)

for key, value in results.items():
    print(f"{key:<40} {value:>15.4f}")

print("=" * 60)
# print(results)
