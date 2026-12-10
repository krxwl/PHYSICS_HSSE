import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from config import CFG
from experiments import equilibrium_experiment, quasistatic_experiment, sudden_compression_experiment
from analysis import save_history, save_records, summarize_sudden
from plotting import plot_history, plot_quasistatic, plot_speed_distribution, plot_wave

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", nargs="?", default="all",
                        choices=["equilibrium","quasistatic","sudden","all"])
    args = parser.parse_args()
    out = Path(CFG.output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps({k:str(v) if isinstance(v,Path) else v
        for k,v in asdict(CFG).items()},indent=2),encoding="utf-8")

    if args.experiment in ("equilibrium","all"):
        sim = equilibrium_experiment(CFG)
        save_history(sim.history,out/"equilibrium"/"history.csv")
        plot_history(sim.history,out/"equilibrium"/"timeseries.png","Равновесие")
        speeds=(sim.vel**2).sum(axis=1)**0.5
        from physics import temperature
        plot_speed_distribution(speeds,temperature(sim.vel,sim.masses,CFG.k_B),
                                CFG.particle_mass,CFG.k_B,out/"equilibrium"/"maxwell.png")
        h = sim.history[1:]
        tail = h[len(h)//2:]
        pw = float(np.mean([r['pressure_wall'] for r in tail]))
        pi = float(np.mean([r['pressure_ideal'] for r in tail]))
        report = dict(pressure_measured=pw, pressure_theory=pi,
                      relative_error_percent=100*abs(pw/pi-1),
                      energy_relative_drift=(sim.history[-1]['kinetic_energy']/sim.history[0]['kinetic_energy']-1))
        (out/'equilibrium'/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(report)
        print("Равновесие: T =",temperature(sim.vel,sim.masses,CFG.k_B),
              "P_ideal =",sim.history[-1]["pressure_ideal"])

    if args.experiment in ("quasistatic","all"):
        sim, records=quasistatic_experiment(CFG)
        save_history(sim.history,out/"quasistatic"/"history.csv")
        save_records(records,out/"quasistatic"/"stages.csv")
        plot_history(sim.history,out/"quasistatic"/"timeseries.png","Квазистатическое сжатие")
        plot_quasistatic(records,out/"quasistatic"/"adiabat.png")
        print("Квазистатика: этапов =",len(records))

    if args.experiment in ("sudden","all"):
        sim, initial=sudden_compression_experiment(CFG)
        save_history(sim.history,out/"sudden"/"history.csv")
        plot_history(sim.history,out/"sudden"/"timeseries.png","Резкое сжатие")
        plot_wave(sim,out/'sudden'/'wave.png')
        np.savez(out/'sudden'/'wave.npz', time=[w[0] for w in sim.wave],
                 density=[w[1] for w in sim.wave], vx=[w[2] for w in sim.wave],
                 piston=[w[3] for w in sim.wave], edges=sim.wave_edges)
        summary=summarize_sudden(initial,sim,CFG)
        (out/"sudden"/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("Резкое сжатие:",json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
