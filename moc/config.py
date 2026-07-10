"""
Simulation configuration.

This replaces the MATLAB `global` block at the top of MESH.m.
All physical constants and numerical-method tolerances live here.

Physics upgrades (Stage 5):
    friction_model : "none" (default, original pulsejet behaviour),
                     "quasi_steady" (Darcy-Weisbach + Churchill 1977),
                     "brunone"      (quasi-steady + Brunone-Vitkovský IAB)
    heat_model     : "none"       (adiabatic, original),
                     "isothermal" (T = T_ambient everywhere — best for
                                   buried low-ΔT distribution networks),
                     "newtonian"  (lumped U_wall coefficient)

Defaults reproduce the original pulsejet solver behaviour exactly.
"""
from dataclasses import dataclass, field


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

    # Initial combustion-chamber overpressure ratio.
    # Pcc_ratio = 1.0  →  flat initial conditions (original behaviour, engine never starts)
    # Pcc_ratio = 1.2  →  20% overpressure in CC at t=0, representing the ignition pulse
    #                      that kicks the engine into its first cycle.
    # The CC region spans k=1 .. k_cc where k_cc = round((Lak + Lcc) / dX).
    # Pressure and density are raised proportionally (same temperature, ideal gas).
    # Acoustic estimate: peak dU ~ (Pcc_ratio-1)*Pa / (Ra*a) ;  M ~ dU/a
    #   ratio=1.1 → dU~25 m/s, M~0.08  (gentle)
    #   ratio=1.2 → dU~51 m/s, M~0.15  (realistic pulsejet)
    #   ratio=1.5 → dU~127 m/s, M~0.38 (strong ignition pulse)
    Pcc_ratio: float = 1.0

    # ------------------------------------------------------------------ #
    # Physics upgrades — defaults reproduce the original adiabatic,
    # frictionless pulsejet behaviour (backward-compatible).
    # ------------------------------------------------------------------ #

    # -- Friction model --
    friction_model: str = "none"
    # "none"          — frictionless (original PhD model)
    # "quasi_steady"  — Darcy-Weisbach with Churchill (1977) friction factor
    # "brunone"       — quasi-steady + Brunone-Vitkovský IAB unsteady correction

    pipe_roughness: float = 5.0e-5   # ε [m] — commercial steel / PE-coated pipe
    mu_gas: float = 1.1e-5           # dynamic viscosity [Pa·s] — CH4 @ 20°C
    brunone_k: float = 0.02          # Brunone k_B coefficient (used only if "brunone")

    # -- Heat transfer model --
    heat_model: str = "none"
    # "none"        — adiabatic (original PhD model)
    # "isothermal"  — T = T_ambient everywhere (best for low-ΔT buried networks)
    # "newtonian"   — lumped overall HTC U_wall [W/m²K]

    U_wall: float = 3.0      # overall wall heat-transfer coefficient [W/m²K]
                              # typical for buried steel pipe, good soil contact
    T_ambient: float = 283.0 # ambient / soil temperature [K] (~10°C at 1m depth)

    def __post_init__(self):
        ratio = self.L / self.dX
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"L/dX must be (close to) an integer, got {ratio!r}. "
                "This is a hard requirement of the original solver's grid."
            )
        valid_friction = {"none", "quasi_steady", "brunone"}
        if self.friction_model not in valid_friction:
            raise ValueError(f"friction_model must be one of {valid_friction}")
        valid_heat = {"none", "isothermal", "newtonian"}
        if self.heat_model not in valid_heat:
            raise ValueError(f"heat_model must be one of {valid_heat}")

