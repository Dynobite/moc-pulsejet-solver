"""Port of THERMO.m: local speed of sound."""
import numpy as np


def sound_speed(P, R, ka):
    """Local speed of sound a = sqrt(ka * P / R). Works on scalars or arrays."""
    return np.sqrt(ka * P / R)
