import numpy as np

class Piston:
    def __init__(self, x, y_length, mass, external_pressure, damping=0.0, fixed=False):
        self.x = float(x)
        self.v = 0.0
        self.y_length = float(y_length)
        self.mass = float(mass)
        self.external_pressure = float(external_pressure)
        self.fixed = fixed
        if damping != 0:
            raise ValueError('Для адиабатического опыта damping должен быть 0')
        self.impulse_gas = 0.0

    def begin_step(self, dt):
        self.impulse_gas = 0.0
        if self.fixed:
            self.v = 0.0
            return
        a = -self.external_pressure*self.y_length/self.mass
        self.x += self.v*dt + 0.5*a*dt**2
        self.v += a*dt

    def collide_particles(self, pos, vel, masses, radius):
        limit = self.x-radius
        for i in np.flatnonzero(pos[:, 0] > limit):
            rel = vel[i, 0]-self.v
            # Устраняем выход центра за границу. Импульс только при сближении.
            if rel <= 0:
                pos[i, 0] = limit
                continue
            pos[i, 0] = 2*limit-pos[i, 0]
            m = masses[i]
            J = 2*m*rel if self.fixed else 2*m*self.mass/(m+self.mass)*rel
            vel[i, 0] -= J/m
            if not self.fixed:
                self.v += J/self.mass
            self.impulse_gas += J
        return pos, vel

    def pressure_from_impulse(self, dt):
        return self.impulse_gas/(self.y_length*dt)
