import numpy as np

def temperature(velocities, masses, k_B=1.0):
    """Температура по поступательной энергии относительно центра масс (2D)."""
    v_cm = np.average(velocities, axis=0, weights=masses)
    dv = velocities - v_cm
    kinetic = 0.5 * np.sum(masses[:, None] * dv**2)
    dof = 2 * len(masses) - 2
    return 2.0 * kinetic / (dof * k_B)

def kinetic_energy(velocities, masses):
    return float(0.5 * np.sum(masses[:, None] * velocities**2))

def ideal_pressure(n, k_B, temp, area):
    return n * k_B * temp / area

def gamma_2d():
    return 2.0

def sound_speed_2d(temp, mass=1.0, k_B=1.0):
    return float(np.sqrt(gamma_2d() * k_B * temp / mass))

def maxwell_speed_pdf(speed, temp, mass=1.0, k_B=1.0):
    speed = np.asarray(speed)
    return mass * speed / (k_B * temp) * np.exp(-mass * speed**2 / (2*k_B*temp))
