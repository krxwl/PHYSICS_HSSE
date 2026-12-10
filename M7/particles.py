"""Инициализация твёрдых дисков и скоростей."""
import numpy as np

def initialize_particles(n, lx, ly, radius, mass, temp, rng, max_tries=2_000_000, k_B=1.0):
    """Размещение на слегка возмущённой решётке исключает начальные перекрытия."""
    nx = int(np.ceil(np.sqrt(n * lx / ly)))
    ny = int(np.ceil(n / nx))
    xs = np.linspace(radius, lx-radius, nx)
    ys = np.linspace(radius, ly-radius, ny)
    points = np.array([(x, y) for y in ys for x in xs], dtype=float)[:n]
    if len(points) != n:
        raise RuntimeError("Не удалось построить начальную решётку.")
    dx = (lx - 2*radius) / max(nx-1, 1)
    dy = (ly - 2*radius) / max(ny-1, 1)
    jitter = 0.08 * min(dx, dy)
    points += rng.uniform(-jitter, jitter, size=points.shape)
    points[:, 0] = np.clip(points[:, 0], radius, lx-radius)
    points[:, 1] = np.clip(points[:, 1], radius, ly-radius)

    for i in range(n):
        d = points[i+1:] - points[i]
        if len(d) and np.any(np.sum(d*d, axis=1) < (2*radius)**2 * 0.98):
            raise RuntimeError("Слишком высокая плотность для выбранной начальной упаковки.")

    velocities = rng.normal(0.0, np.sqrt(k_B*temp/mass), size=(n, 2))
    velocities -= velocities.mean(axis=0)
    dof = 2*n
    current = 0.5 * mass * np.sum(velocities**2)
    target = 0.5 * dof * k_B * temp
    velocities *= np.sqrt(target/current)
    masses = np.full(n, mass, dtype=float)
    return points, velocities, masses
