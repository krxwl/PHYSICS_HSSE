from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # Размерность и газ (безразмерная система единиц: m=k_B=1).
    n_particles: int = 1000
    particle_mass: float = 1.0
    radius: float = 0.012
    k_B: float = 1.0
    temperature0: float = 1.0
    lx0: float = 10.0
    ly: float = 10.0
    seed: int = 20261210

    # Численное интегрирование.
    dt: float = 0.002
    steps_equilibrium: int = 30000
    sample_every: int = 100
    collision_iterations: int = 3

    # Поршень
    piston_mass: float = 100.0
    external_pressure_initial: float = 10.0
    external_pressure_final: float = 22.0
    piston_damping: float = 0.0

    # Эксперименты.
    quasistatic_stages: int = 21
    quasistatic_stage_steps: int = 12000
    sudden_steps: int = 100000
    output_dir: Path = Path("results")

    @property
    def area0(self):
        return self.lx0 * self.ly

    @property
    def packing_fraction(self):
        import math
        return self.n_particles * math.pi * self.radius**2 / self.area0

CFG = Config()
