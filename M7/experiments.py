"""Запуски трёх обязательных физических экспериментов."""
from dataclasses import replace
from simulation import Simulation
import numpy as np

def equilibrium_experiment(cfg):
    sim = Simulation(cfg, external_pressure=cfg.external_pressure_initial)
    sim.run(cfg.steps_equilibrium)
    return sim

def quasistatic_experiment(cfg):
    sim = Simulation(cfg, external_pressure=cfg.external_pressure_initial)
    sim.run(cfg.steps_equilibrium // 3)
    records = []
    pressures = np.linspace(cfg.external_pressure_initial,
                            cfg.external_pressure_final, cfg.quasistatic_stages)
    for p in pressures:
        sim.set_external_pressure(float(p))
        sim.run(cfg.quasistatic_stage_steps, sample_initial=False)
        # Усредняем последние 30% измерений этапа.
        h = sim.history[-max(3, int(0.3*cfg.quasistatic_stage_steps/cfg.sample_every)):]
        records.append({
            "external_pressure": p,
            "area_mean": float(np.mean([x["area"] for x in h])),
            "temperature_mean": float(np.mean([x["temperature"] for x in h])),
            "pressure_mean": float(np.mean([x["pressure_ideal"] for x in h])),
        })
    return sim, records

def sudden_compression_experiment(cfg):
    sim = Simulation(cfg, external_pressure=cfg.external_pressure_initial)
    sim.run(cfg.steps_equilibrium // 3)
    initial = {
        "area": sim.area,
        "temperature": float(np.mean([x["temperature"] for x in sim.history[-10:]])),
        "pressure": float(np.mean([x["pressure_ideal"] for x in sim.history[-10:]])),
    }
    sim.set_external_pressure(cfg.external_pressure_final)
    sim.run(cfg.sudden_steps, sample_initial=False)
    return sim, initial
