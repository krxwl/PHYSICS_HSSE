from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from physics import maxwell_speed_pdf

def plot_history(history, out, title):
    if not history:
        return
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    t = np.array([x["time"] for x in history])
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0,0].plot(t, [x["temperature"] for x in history]); ax[0,0].set_ylabel("T")
    ax[0,1].plot(t, [x["area"] for x in history]); ax[0,1].set_ylabel("Area")
    ax[1,0].plot(t, [x["pressure_wall"] for x in history], alpha=.55, label="wall")
    ax[1,0].plot(t, [x["pressure_ideal"] for x in history], label="ideal")
    ax[1,0].plot(t, [x["pressure_external"] for x in history], label="external")
    ax[1,0].set_ylabel("P"); ax[1,0].legend()
    ax[1,1].plot(t, [x["piston_velocity"] for x in history]); ax[1,1].set_ylabel("Piston velocity")
    for a in ax.flat: a.set_xlabel("time"); a.grid(True, alpha=.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)

def plot_quasistatic(records, out):
    if not records: return
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    a = np.array([r["area_mean"] for r in records])
    t = np.array([r["temperature_mean"] for r in records])
    p = np.array([r["pressure_mean"] for r in records])
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    ax[0].plot(a,p,"o-"); ax[0].set(xlabel="Area",ylabel="P",title="P(A)")
    ax[1].plot(a,t,"o-"); ax[1].set(xlabel="Area",ylabel="T",title="T(A)")
    ax[2].plot(a,p*a*a,"o-"); ax[2].set(xlabel="Area",ylabel="P A²",title="Проверка Пуассона")
    ax[3].plot(a,t*a,"o-"); ax[3].set(xlabel="Area",ylabel="T A",title="Проверка Пуассона")
    for x in ax: x.grid(True,alpha=.3)
    fig.tight_layout(); fig.savefig(out,dpi=150); plt.close(fig)

def plot_speed_distribution(speeds, temp, mass, k_B, out):
    out = Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(speeds,bins=35,density=True,alpha=.55,label="Моделирование")
    x=np.linspace(0,max(speeds)*1.05,300)
    ax.plot(x,maxwell_speed_pdf(x,temp,mass,k_B),label="Максвелл (2D)")
    ax.set(xlabel="Скорость",ylabel="Плотность вероятности")
    ax.legend(); ax.grid(True,alpha=.3); fig.tight_layout(); fig.savefig(out,dpi=150); plt.close(fig)


def plot_wave(sim, out):
    times = np.array([w[0] for w in sim.wave])
    edges = sim.wave_edges
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for i, label in ((0, 'Плотность'), (1, 'Средняя скорость vx')):
        z = np.array([w[i+1] for w in sim.wave])
        mesh = ax[i].pcolormesh((edges[:-1]+edges[1:])/2, times, z, shading='auto')
        ax[i].plot([w[3] for w in sim.wave], times, 'k-', label='Поршень')
        ax[i].set(xlabel='x', ylabel='Время после скачка', title=label)
        ax[i].legend(); fig.colorbar(mesh, ax=ax[i])
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
