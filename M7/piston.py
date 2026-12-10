import numpy as np

class Piston:
    def __init__(self, x, y_length, mass, external_pressure, damping=0.0):
        self.x = float(x)
        self.v = 0.0
        self.y_length = float(y_length)
        self.mass = float(mass)
        self.external_pressure = float(external_pressure)
        self.damping = float(damping)
        self.impulse_gas = 0.0

    def begin_step(self, dt):
        self.impulse_gas = 0.0
        self.v += (-self.external_pressure*self.y_length/self.mass
                   - self.damping*self.v/self.mass) * dt
        self.x += self.v * dt

    def collide_particles(self, pos, vel, masses, radius):
        """Отражает частицы от поршня и возвращает переданный поршню импульс."""
        limit = self.x - radius
        hit = pos[:, 0] > limit
        for i in np.flatnonzero(hit):
            pos[i, 0] = 2.0*limit - pos[i, 0]
            rel = vel[i, 0] - self.v
            if abs(rel) > 1e-14:
                impulse = 2.0 * masses[i] * rel
                vel[i, 0] = 2.0 * self.v - vel[i, 0]
                self.impulse_gas += impulse
                self.v += impulse / self.mass
        return pos, vel

    def pressure_from_impulse(self, dt):
        return self.impulse_gas / (self.y_length * dt)
