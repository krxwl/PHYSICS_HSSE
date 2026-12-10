import numpy as np
from particles import initialize_particles
from collisions import resolve_disk_collisions, reflect_fixed_walls
from physics import temperature, kinetic_energy, ideal_pressure
from piston import Piston

class Simulation:
    def __init__(self, cfg, external_pressure=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.pos, self.vel, self.masses = initialize_particles(
            cfg.n_particles, cfg.lx0, cfg.ly, cfg.radius,
            cfg.particle_mass, cfg.temperature0, self.rng)
        self.piston = Piston(cfg.lx0, cfg.ly, cfg.piston_mass,
                             cfg.external_pressure_initial if external_pressure is None else external_pressure,
                             cfg.piston_damping)
        self.time = 0.0
        self.step_index = 0
        self.history = []

    @property
    def area(self):
        return self.piston.x * self.cfg.ly

    def sample(self, wall_pressure=None):
        t = temperature(self.vel, self.masses, self.cfg.k_B)
        p_ideal = ideal_pressure(len(self.pos), self.cfg.k_B, t, self.area)
        self.history.append({
            "time": self.time, "area": self.area, "lx": self.piston.x,
            "temperature": t, "pressure_ideal": p_ideal,
            "pressure_wall": np.nan if wall_pressure is None else wall_pressure,
            "piston_velocity": self.piston.v,
            "kinetic_energy": kinetic_energy(self.vel, self.masses),
        })

    def step(self):
        c = self.cfg
        dt = c.dt
        self.piston.begin_step(dt)
        self.piston.x = max(self.piston.x, 2.0*c.radius + 1e-6)
        self.pos += self.vel * dt
        self.pos, self.vel = reflect_fixed_walls(
            self.pos, self.vel, c.radius, self.piston.x, c.ly)
        self.pos, self.vel = self.piston.collide_particles(
            self.pos, self.vel, self.masses, c.radius)
        resolve_disk_collisions(self.pos, self.vel, c.radius, self.masses,
                                c.collision_iterations)
        self.pos, self.vel = reflect_fixed_walls(
            self.pos, self.vel, c.radius, self.piston.x, c.ly)
        self.pos, self.vel = self.piston.collide_particles(
            self.pos, self.vel, self.masses, c.radius)
        self.time += dt
        self.step_index += 1
        pressure = self.piston.pressure_from_impulse(dt)
        if self.step_index % c.sample_every == 0:
            self.sample(pressure)
        return pressure

    def run(self, steps, sample_initial=True):
        if sample_initial and not self.history:
            self.sample()
        for _ in range(steps):
            self.step()
        return self.history

    def set_external_pressure(self, pressure):
        if pressure <= 0:
            raise ValueError("Внешнее давление должно быть положительным.")
        self.piston.external_pressure = float(pressure)
