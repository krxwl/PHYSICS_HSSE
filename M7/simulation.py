import numpy as np
from particles import initialize_particles
from collisions import resolve_disk_collisions, reflect_fixed_walls
from physics import temperature, kinetic_energy, ideal_pressure
from piston import Piston

class Simulation:
    def __init__(self, cfg, external_pressure=None, fixed_piston=False):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.pos, self.vel, self.masses = initialize_particles(
            cfg.n_particles, cfg.lx0, cfg.ly, cfg.radius,
            cfg.particle_mass, cfg.temperature0, self.rng, k_B=cfg.k_B)
        self.piston = Piston(cfg.lx0, cfg.ly, cfg.piston_mass,
            cfg.external_pressure_initial if external_pressure is None else external_pressure,
            cfg.piston_damping, fixed=fixed_piston)
        self.time = 0.0
        self.step_index = 0
        self.history = []
        self.impulse_window = 0.0
        self.time_window = 0.0
        self.external_work = 0.0
        self.energy0 = kinetic_energy(self.vel, self.masses)
        self.wave = []

    @property
    def area(self):
        return self.piston.x*self.cfg.ly

    def sample(self, wall_pressure=None):
        t = temperature(self.vel, self.masses, self.cfg.k_B)
        p = ideal_pressure(len(self.pos), self.cfg.k_B, t, self.area)
        e = kinetic_energy(self.vel, self.masses)
        ep = 0.5*self.piston.mass*self.piston.v**2
        self.history.append(dict(time=self.time, area=self.area, lx=self.piston.x,
            temperature=t, pressure_ideal=p,
            pressure_wall=np.nan if wall_pressure is None else wall_pressure,
            pressure_external=self.piston.external_pressure,
            piston_velocity=self.piston.v, kinetic_energy=e, piston_energy=ep,
            external_work=self.external_work,
            energy_balance_error=e+ep-self.energy0-self.external_work))

    def step(self):
        c = self.cfg
        dt = c.dt
        old_area = self.area
        self.piston.begin_step(dt)
        if self.piston.x <= 2*c.radius:
            raise RuntimeError('Поршень вышел за физически допустимую границу')
        self.external_work -= self.piston.external_pressure*(self.area-old_area)
        self.pos += self.vel*dt
        reflect_fixed_walls(self.pos, self.vel, c.radius, self.piston.x, c.ly)
        self.piston.collide_particles(self.pos, self.vel, self.masses, c.radius)
        resolve_disk_collisions(self.pos, self.vel, c.radius, self.masses, c.collision_iterations)
        reflect_fixed_walls(self.pos, self.vel, c.radius, self.piston.x, c.ly)
        self.piston.collide_particles(self.pos, self.vel, self.masses, c.radius)
        self.time += dt
        self.step_index += 1
        self.impulse_window += self.piston.impulse_gas
        self.time_window += dt
        if self.step_index % c.sample_every == 0:
            self.sample(self.impulse_window/(c.ly*self.time_window))
            self.impulse_window = self.time_window = 0.0
        return self.piston.pressure_from_impulse(dt)

    def run(self, steps, sample_initial=True):
        if sample_initial and not self.history:
            self.sample()
        for _ in range(steps):
            self.step()
        return self.history

    def set_external_pressure(self, pressure):
        if pressure <= 0:
            raise ValueError('Внешнее давление должно быть положительным.')
        self.piston.external_pressure = float(pressure)

    def sample_wave(self, edges, t0):
        # Фиксированные полосы в лабораторной системе, не движутся с поршнем.
        counts = np.histogram(self.pos[:, 0], bins=edges)[0]
        sums = np.histogram(self.pos[:, 0], bins=edges, weights=self.vel[:, 0])[0]
        widths = np.maximum(0., np.minimum(edges[1:], self.piston.x)-edges[:-1])
        density = np.divide(counts, widths*self.cfg.ly, out=np.full(len(counts), np.nan), where=widths>0)
        vx = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts>0)
        self.wave.append((self.time-t0, density, vx, self.piston.x))
