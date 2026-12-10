import numpy as np
from collisions import resolve_disk_collisions

def test_pair_momentum_and_energy_conserved():
    pos=np.array([[0.0,0.0],[0.9,0.0]])
    vel=np.array([[2.0,0.4],[-1.0,-0.2]])
    masses=np.array([1.0,2.0])
    p0=(masses[:,None]*vel).sum(axis=0)
    e0=0.5*np.sum(masses[:,None]*vel**2)
    resolve_disk_collisions(pos,vel,0.5,masses)
    p1=(masses[:,None]*vel).sum(axis=0)
    e1=0.5*np.sum(masses[:,None]*vel**2)
    assert np.allclose(p0,p1)
    assert np.isclose(e0,e1)
