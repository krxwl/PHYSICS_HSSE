"""Повторные опыты для подавления статистического шума фронта сжатия."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
import json
from analysis import ensemble_wave_speed
from config import CFG
from experiments import equilibrium_experiment

def one(seed):
    cfg = replace(CFG, seed=seed)
    sim = equilibrium_experiment(cfg)
    sim.piston.fixed = False
    sim.set_external_pressure(cfg.external_pressure_final)
    edges = np.linspace(0, cfg.lx0, 21)
    t0 = sim.time
    sim.sample_wave(edges,t0)
    stride = round(0.04/cfg.dt)
    for i in range(round(12/cfg.dt)):
        sim.step()
        if (i+1)%stride==0:
            sim.sample_wave(edges,t0)
    return np.array([w[0] for w in sim.wave]),np.array([w[1] for w in sim.wave]),np.array([w[2] for w in sim.wave]),np.array([w[3] for w in sim.wave])

def main():
    seeds = list(range(CFG.seed+1,CFG.seed+13))
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(one,seeds))
    t=runs[0][0]; density=np.array([r[1] for r in runs]); vx=np.array([r[2] for r in runs]); piston=np.array([r[3] for r in runs])
    out=Path(CFG.output_dir)/'sudden'; out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'wave_ensemble.npz', time=t, density=density,vx=vx,piston=piston,edges=np.linspace(0,CFG.lx0,21),seeds=seeds)

    result=ensemble_wave_speed(out/'wave_ensemble.npz',out/'wave_fit.png')
    (out/'wave_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
