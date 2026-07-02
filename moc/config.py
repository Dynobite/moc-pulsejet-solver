"""
Simulation configuration.

This replaces the MATLAB `global` block at the top of MESH.m.
All physical constants and numerical-method tolerances live here.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # --- Gas properties ---
    ka: float = 1.33        # ratio of specific heats (adiabatic index)
    Pa: float = 101325.0    # atmospheric pressure [Pa]
    Ta: float = 293.0       # atmospheric temperature [K]
    Ra: float = 1.19        # atmospheric density [kg/m3]
    Rg: float = 287.5       # specific gas constant [J/(kg*K)]

    # --- Channel / engine geometry ---
    L: float = 0.843        # total channel length [m]
    Lak: float = 0.11       # aerodynamic valve length [m]
    Xinj: float = 0.01375   # injector position rel. to start of comb. chamber [m]
    Lcc: float = 0.105      # combustion chamber length [m]
    Vk: float = 0.00029     # combustion chamber volume [m3]

    # --- Time / combustion ---
    Tcomp: float = 0.0008   # total simulated physical time [s]
    Uf: float = 0.8         # flame-front propagation speed [m/s]

    # --- Numerical discretization ---
    dt: float = 2.0e-6      # time step [s]
    dX: float = 3.0e-3      # spatial step [m]  (L / dX must be an integer!)

    # --- Predictor-corrector iteration controls ---
    ITL: int = 15           # max iterations: characteristic-line location
    ITC: int = 20           # max iterations: corrector
    EL: float = 1.0e-3      # convergence tol: location [m]
    ECU: float = 1.0e-3     # convergence tol: velocity [m/s]
    ECP: float = 1.0e-3     # convergence tol: pressure [Pa]
    ECR: float = 1.0e-3     # convergence tol: density [kg/m3]

    # --- Initial conditions (uniform along the channel) ---
    Pini: float = 101325.0
    Rini: float = 1.19
    Uini: float = 1.0e-4

    def __post_init__(self):
        ratio = self.L / self.dX
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"L/dX must be (close to) an integer, got {ratio!r}. "
                "This is a hard requirement of the original solver's grid."
            )
