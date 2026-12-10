import numpy as np
from collections import defaultdict

def build_cell_pairs(pos, cell_size):
    """Генерирует уникальные пары из одинаковых и соседних ячеек."""
    cells = defaultdict(list)
    keys = np.floor(pos / cell_size).astype(int)
    for i, key in enumerate(keys):
        cells[tuple(key)].append(i)
    pairs = set()
    offsets = [(0,0), (1,0), (-1,1), (0,1), (1,1)]
    for key, ids in cells.items():
        for dx, dy in offsets:
            other = tuple((key[0]+dx, key[1]+dy))
            if other not in cells:
                continue
            js = cells[other]
            if dx == 0 and dy == 0:
                for a in range(len(ids)):
                    for b in range(a+1, len(ids)):
                        pairs.add((ids[a], ids[b]))
            else:
                for i in ids:
                    for j in js:
                        pairs.add((min(i,j), max(i,j)))
    return list(pairs)

def resolve_disk_collisions(pos, vel, radius, masses, iterations=2):
    """Упругое столкновение равных/неравных дисков с коррекцией перекрытия."""
    n = len(pos)
    if n < 2:
        return 0
    cell_size = 2.0 * radius
    count = 0
    for _ in range(iterations):
        pairs = build_cell_pairs(pos, cell_size)
        changed = False
        for i, j in pairs:
            delta = pos[j] - pos[i]
            d2 = float(delta @ delta)
            min_d = 2.0 * radius
            if d2 >= min_d*min_d:
                continue
            dist = np.sqrt(max(d2, 1e-30))
            normal = delta / dist
            overlap = min_d - dist
            inv_i, inv_j = 1.0/masses[i], 1.0/masses[j]
            pos[i] -= normal * overlap * (inv_i/(inv_i+inv_j))
            pos[j] += normal * overlap * (inv_j/(inv_i+inv_j))
            rel = float((vel[j]-vel[i]) @ normal)
            if rel < 0.0:
                impulse = -2.0 * rel / (inv_i + inv_j)
                vel[i] -= impulse * inv_i * normal
                vel[j] += impulse * inv_j * normal
            count += 1
            changed = True
        if not changed:
            break
    return count

def reflect_fixed_walls(pos, vel, radius, lx, ly):
    """Упругое отражение от левой, верхней и нижней неподвижных стенок."""
    for axis, upper in ((0, lx-radius), (1, ly-radius)):
        lower = radius
        low = pos[:, axis] < lower
        pos[low, axis] = lower + (lower-pos[low, axis])
        vel[low, axis] = np.abs(vel[low, axis])
        high = pos[:, axis] > upper
        pos[high, axis] = upper - (pos[high, axis]-upper)
        vel[high, axis] = -np.abs(vel[high, axis])
    return pos, vel
