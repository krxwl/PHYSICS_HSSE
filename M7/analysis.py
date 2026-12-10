"""Сохранение таблиц и сравнение с теоретическими соотношениями."""
import csv
from pathlib import Path
import numpy as np
from physics import gamma_2d, sound_speed_2d

def save_history(history, path):
    if not history:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

def save_records(records, path):
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

def adiabatic_prediction(area0, temp0, area1, gamma=None):
    gamma = gamma_2d() if gamma is None else gamma
    return temp0 * (area0/area1)**(gamma-1)

def summarize_sudden(initial, sim, cfg):
    tail = sim.history[-max(5, int(0.2*len(sim.history))):]
    area_f = float(np.mean([x["area"] for x in tail]))
    temp_f = float(np.mean([x["temperature"] for x in tail]))
    return {
        "area_initial": initial["area"],
        "temperature_initial": initial["temperature"],
        "area_final_mean": area_f,
        "temperature_final_mean": temp_f,
        "temperature_adiabatic_reversible_prediction": adiabatic_prediction(
            initial["area"], initial["temperature"], area_f),
        "sound_speed_initial_theory": sound_speed_2d(
            initial["temperature"], cfg.particle_mass, cfg.k_B),
        "gamma_2d": gamma_2d(),
    }
