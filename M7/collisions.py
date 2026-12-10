import numpy as np
from numba import njit

@njit(cache=True)
def resolve_disk_collisions(pos, vel, radius, masses, iterations=3):
    """Упругие столкновения дисков; поиск соседей по ячейкам."""
    n = len(pos)
    if n < 2:
        return 0
    diameter = 2.0 * radius
    cell_size = 2.0 * diameter
    count = 0
    for _ in range(iterations):
        xmin = np.min(pos[:, 0]); ymin = np.min(pos[:, 1])
        nx = int((np.max(pos[:, 0]) - xmin) / cell_size) + 1
        ny = int((np.max(pos[:, 1]) - ymin) / cell_size) + 1
        head = np.full(nx * ny, -1, dtype=np.int64)
        nxt = np.empty(n, dtype=np.int64)
        ix = np.empty(n, dtype=np.int64); iy = np.empty(n, dtype=np.int64)
        for i in range(n):
            ix[i] = int((pos[i, 0] - xmin) / cell_size)
            iy[i] = int((pos[i, 1] - ymin) / cell_size)
            k = ix[i] + nx * iy[i]
            nxt[i] = head[k]; head[k] = i
        changed = False
        for i in range(n):
            for yy in range(max(0, iy[i]-1), min(ny, iy[i]+2)):
                for xx in range(max(0, ix[i]-1), min(nx, ix[i]+2)):
                    j = head[xx + nx*yy]
                    while j != -1:
                        if j > i:
                            dx = pos[j, 0]-pos[i, 0]; dy = pos[j, 1]-pos[i, 1]
                            d2 = dx*dx + dy*dy
                            if d2 < diameter*diameter:
                                dist = np.sqrt(d2)
                                if dist > 1e-14:
                                    ex = dx/dist; ey = dy/dist
                                else:
                                    ex = 1.0; ey = 0.0
                                wi = 1.0/masses[i]; wj = 1.0/masses[j]
                                correction = (diameter-dist)/(wi+wj)
                                pos[i, 0] -= ex*correction*wi; pos[i, 1] -= ey*correction*wi
                                pos[j, 0] += ex*correction*wj; pos[j, 1] += ey*correction*wj
                                rel = (vel[j, 0]-vel[i, 0])*ex + (vel[j, 1]-vel[i, 1])*ey
                                if rel < 0.0:
                                    impulse = -2.0*rel/(wi+wj)
                                    vel[i, 0] -= impulse*wi*ex; vel[i, 1] -= impulse*wi*ey
                                    vel[j, 0] += impulse*wj*ex; vel[j, 1] += impulse*wj*ey
                                    count += 1
                                changed = True
                        j = nxt[j]
        if not changed:
            break
    return count


def reflect_fixed_walls(pos, vel, radius, lx, ly):
    """Только левая, нижняя и верхняя стенки. Правая — Piston."""
    for axis, boundary, sign in ((0, radius, 1), (1, radius, 1),
                                 (1, ly-radius, -1)):
        hit = sign * (pos[:, axis]-boundary) < 0
        pos[hit, axis] = 2*boundary-pos[hit, axis]
        vel[hit, axis] = sign*np.abs(vel[hit, axis])
    return pos, vel
