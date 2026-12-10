"""Контроль шага и релаксации из немаксвелловского состояния."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from config import CFG
from simulation import Simulation
from experiments import equilibrium_experiment, sudden_compression_experiment
from analysis import summarize_sudden
from physics import temperature


def main():
    out=Path(CFG.output_dir)/'validation'; out.mkdir(parents=True,exist_ok=True)
    sim=Simulation(CFG,fixed_piston=True)
    # Все частицы изначально имеют почти одну и ту же скорость.
    angles=sim.rng.uniform(0,2*np.pi,CFG.n_particles)
    sim.vel[:]=np.sqrt(2*CFG.k_B*CFG.temperature0/CFG.particle_mass)*np.column_stack((np.cos(angles),np.sin(angles)))
    s0=np.linalg.norm(sim.vel,axis=1)
    sim.run(CFG.steps_equilibrium)
    sf=np.linalg.norm(sim.vel,axis=1)
    import matplotlib.pyplot as plt
    from physics import maxwell_speed_pdf
    fig,ax=plt.subplots(figsize=(7,4))
    x=np.linspace(0,4,300); ax.hist(sf,bins=32,density=True,alpha=.55,label='После релаксации'); ax.plot(x,maxwell_speed_pdf(x,CFG.temperature0),label='Максвелл (2D)'); ax.axvline(s0.mean(),ls='--',color='black',label='Начальная скорость'); ax.set(xlabel='Скорость',ylabel='Плотность вероятности'); ax.legend(); fig.tight_layout(); fig.savefig(out/'relaxation.png',dpi=150); plt.close(fig)
    relaxation=dict(initial_speed_std=float(s0.std()),final_speed_std=float(sf.std()),maxwell_speed_std=float(np.sqrt((4-np.pi)/2)),temperature_final=temperature(sim.vel,sim.masses,CFG.k_B),pressure_mean=float(np.mean([r['pressure_wall'] for r in sim.history[len(sim.history)//2:]])))
    cfg=replace(CFG,dt=CFG.dt/2,steps_equilibrium=2*CFG.steps_equilibrium,sample_every=2*CFG.sample_every,sudden_steps=2*CFG.sudden_steps)
    sim,initial=sudden_compression_experiment(cfg)
    r=summarize_sudden(initial,sim,cfg)
    h=sim.history[1:cfg.steps_equilibrium//cfg.sample_every+1]; tail=h[len(h)//2:]
    r['fixed_pressure_measured']=float(np.mean([x['pressure_wall'] for x in tail]))
    r['max_energy_balance_error']=float(max(abs(x['energy_balance_error']) for x in sim.history))
    r['min_final_pair_distance']=float(min(np.linalg.norm(sim.pos[i+1:]-sim.pos[i],axis=1).min() for i in range(len(sim.pos)-1)))
    r['dt']=cfg.dt
    (out/'summary.json').write_text(json.dumps(dict(relaxation=relaxation,half_step=r),indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
