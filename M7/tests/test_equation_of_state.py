from physics import ideal_pressure, gamma_2d, sound_speed_2d
import numpy as np

def test_ideal_gas_law():
    n,k,t,a=100,1.0,2.0,20.0
    assert ideal_pressure(n,k,t,a)*a == n*k*t

def test_two_dimensional_gamma_and_sound_speed():
    assert gamma_2d()==2.0
    assert np.isclose(sound_speed_2d(2.0,1.0,1.0),2.0)
