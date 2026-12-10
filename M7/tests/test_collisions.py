import numpy as np
from collisions import resolve_disk_collisions

def test_equal_mass_head_on_collision():
    pos=np.array([[0.0,0.0],[0.9,0.0]])
    vel=np.array([[1.0,0.0],[-1.0,0.0]])
    m=np.ones(2)
    e0=np.sum(vel**2)
    resolve_disk_collisions(pos,vel,0.5,m,iterations=2)
    assert np.allclose(vel, [[-1.0,0.0],[1.0,0.0]])
    assert np.isclose(np.sum(vel**2),e0)

def test_no_collision_when_separating():
    pos=np.array([[0.0,0.0],[0.9,0.0]])
    vel=np.array([[-1.0,0.0],[1.0,0.0]])
    before=vel.copy()
    resolve_disk_collisions(pos,vel,0.5,np.ones(2))
    assert np.allclose(vel,before)
