from simulation import Simulation
import numpy as np
from physics import temperature, kinetic_energy


def equilibrium_experiment(cfg):
    sim = Simulation(cfg, fixed_piston=True)
    sim.run(cfg.steps_equilibrium)
    return sim


def quasistatic_experiment(cfg):
    sim = equilibrium_experiment(cfg)
    sim.piston.fixed = False
    records = []
    p0 = cfg.external_pressure_initial
    a0 = sim.area
    t0 = temperature(sim.vel, sim.masses, cfg.k_B)
    pressures = np.linspace(p0, cfg.external_pressure_final, cfg.quasistatic_stages)
    for p in pressures:
        sim.set_external_pressure(float(p))
        start = len(sim.history)
        sim.run(cfg.quasistatic_stage_steps, sample_initial=False)
        stage = sim.history[start:]
        h = stage[-max(1, int(0.5*len(stage))):]
        a = float(np.mean([x['area'] for x in h]))
        t = float(np.mean([x['temperature'] for x in h]))
        pw = float(np.mean([x['pressure_wall'] for x in h]))
        records.append(dict(external_pressure=float(p), area_mean=a, temperature_mean=t,
            pressure_mean=pw, area_theory=a0*(p0/p)**0.5,
            temperature_theory=t0*(p/p0)**0.5, PA2_relative=pw*a*a/(p0*a0*a0),
            TA_relative=t*a/(t0*a0), piston_velocity_rms=float(np.sqrt(np.mean([x['piston_velocity']**2 for x in h])))))
    return sim, records


def sudden_compression_experiment(cfg):
    sim = equilibrium_experiment(cfg)
    initial = dict(area=sim.area, temperature=temperature(sim.vel, sim.masses, cfg.k_B),
                   energy=kinetic_energy(sim.vel, sim.masses), pressure=cfg.external_pressure_initial)
    sim.piston.fixed = False
    sim.set_external_pressure(cfg.external_pressure_final)
    sim.wave_edges = np.linspace(0, cfg.lx0, 21)
    t0 = sim.time
    sim.sudden_start = t0
    sim.sample_wave(sim.wave_edges, t0)
    stride = max(1, round(0.04/cfg.dt))
    for i in range(cfg.sudden_steps):
        sim.step()
        if (i+1) % stride == 0 and sim.time-t0 <= 2*cfg.lx0/np.sqrt(2*cfg.k_B*initial['temperature']/cfg.particle_mass):
            sim.sample_wave(sim.wave_edges, t0)
    return sim, initial
