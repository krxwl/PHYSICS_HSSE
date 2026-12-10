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

def measure_wave_speed(sim):
    """Оценка скорости по времени первого выраженного минимума средней vx."""
    times = np.array([w[0] for w in sim.wave])
    if len(times) < 20:
        return dict(sound_speed_measured=None, wave_reason="Недостаточно данных")
    vx = np.array([w[2] for w in sim.wave])
    edges = sim.wave_edges
    dt = float(np.median(np.diff(times)))
    window = max(3, round(0.6/dt)); window += (window % 2 == 0)
    kernel = np.ones(window)/window
    xs, ts, amplitudes = [], [], []
    for left in (2, 3, 4, 5, 6):
        a, b = 2*left, 2*left+2
        if b >= len(edges) or edges[b] >= min(w[3] for w in sim.wave):
            continue
        u = np.mean(vx[:, a:b], axis=1)
        if not np.all(np.isfinite(u)):
            continue
        smooth = np.convolve(u, kernel, mode='valid')
        tt = times[window//2:window//2+len(smooth)]
        candidates = np.flatnonzero((smooth[1:-1] < smooth[:-2]) &
                                    (smooth[1:-1] <= smooth[2:]) &
                                    (smooth[1:-1] < -0.15)) + 1
        if len(candidates):
            j = candidates[0]
            xs.append(float((edges[a]+edges[b])/2)); ts.append(float(tt[j])); amplitudes.append(float(smooth[j]))
    result = dict(wave_probe_x=xs, wave_arrival_time=ts, wave_min_velocity=amplitudes,
                  sound_speed_measured=None)
    if len(xs) < 3:
        result['wave_reason'] = 'Недостаточно выраженных фронтов'; return result
    slope, intercept = np.polyfit(xs, ts, 1)
    residual = np.sum((np.array(ts)-(slope*np.array(xs)+intercept))**2)
    total = np.sum((np.array(ts)-np.mean(ts))**2)
    r2 = float(1-residual/total) if total > 0 else 0.
    result['wave_fit_r2'] = r2
    if slope >= 0 or r2 < 0.8:
        result['wave_reason'] = 'Фронт не выделен надежно'; return result
    result['sound_speed_measured'] = float(-1/slope)
    return result


def summarize_sudden(initial, sim, cfg):
    h = [x for x in sim.history if x['time'] > sim.sudden_start]
    tail = h[-max(1, int(0.2*len(h))):]
    af = float(np.mean([x['area'] for x in tail]))
    tf = float(np.mean([x['temperature'] for x in tail]))
    pf = cfg.external_pressure_final
    a_theory = (initial['energy']+pf*initial['area'])/(2*pf)
    t_theory = pf*a_theory/(cfg.n_particles*cfg.k_B)
    c_theory = sound_speed_2d(initial['temperature'], cfg.particle_mass, cfg.k_B)
    out = dict(area_initial=initial['area'], temperature_initial=initial['temperature'],
        area_final_mean=af, temperature_final_mean=tf, area_final_theory=a_theory,
        temperature_final_theory=t_theory, area_error_percent=100*abs(af/a_theory-1),
        temperature_error_percent=100*abs(tf/t_theory-1),
        pressure_wall_final_mean=float(np.mean([x['pressure_wall'] for x in tail])),
        piston_velocity_rms=float(np.sqrt(np.mean([x['piston_velocity']**2 for x in tail]))),
        area_std=float(np.std([x['area'] for x in tail])),
        sound_speed_initial_theory=c_theory, gamma_2d=gamma_2d())
    out.update(measure_wave_speed(sim))
    if out['sound_speed_measured'] is not None:
        out['sound_speed_difference_percent'] = 100*abs(out['sound_speed_measured']/c_theory-1)
    return out


def ensemble_wave_speed(path, out=None):
    """Скорость фронта по первому пересечению порога средним потоком.
    Усреднение независимых реализаций, сглаживание 0.44 ед. времени.
    Порог задаётся в единицах начальной тепловой скорости sqrt(kT/m).
    """
    w=np.load(path); times=w['time']; edges=w['edges']; v=w['vx']
    # Датчики шириной 1 расположены до минимального положения поршня.
    xs=np.arange(2.,7.)
    signals=[]
    for x in xs:
        a=np.searchsorted(edges,x-.5); b=np.searchsorted(edges,x+.5)
        signals.append(np.nanmean(v[:,:,a:b],axis=(0,2)))
    smooth=np.array([np.convolve(u,np.ones(11)/11,'valid') for u in signals]); t=times[5:-5]
    fits={}
    for threshold in (.10,.15,.20,.25,.30):
        arrivals=[]
        for u in smooth:
            hits=np.flatnonzero(u < -threshold)
            if not len(hits): break
            j=hits[0]
            # Линейная интерполяция момента пересечения.
            arrivals.append(float(t[j] if j==0 else t[j-1]+(-threshold-u[j-1])*(t[j]-t[j-1])/(u[j]-u[j-1])))
        if len(arrivals)!=len(xs): continue
        slope,intercept=np.polyfit(xs,arrivals,1)
        r2=float(np.corrcoef(xs,arrivals)[0,1]**2)
        if slope<0: fits[f'{threshold:.2f}']=dict(speed=float(-1/slope),arrival_times=arrivals,r2=r2,intercept=float(intercept))
    fit=fits['0.20']; c=sound_speed_2d(1.0)
    result=dict(n_runs=len(w['seeds']),probe_x=xs.tolist(),threshold=0.2,speed_measured=fit['speed'],speed_theory=c,difference_percent=100*abs(fit['speed']/c-1),threshold_fits=fits)
    if out is not None:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        for x,u,arrival in zip(xs,smooth,fit['arrival_times']):
            ax[0].plot(t,u,label=f'x={x:g}'); ax[0].plot(arrival,-.2,'ko',ms=3)
        ax[0].axhline(-.2,color='black',ls='--',lw=.8); ax[0].set(xlabel='Время после скачка',ylabel='Средняя vx',xlim=(0,8)); ax[0].legend(fontsize=8); ax[0].grid(alpha=.25)
        ax[1].plot(xs,fit['arrival_times'],'o',label='Измерения'); ax[1].plot(xs,fit['intercept']-xs/fit['speed'],label=f'c = {fit["speed"]:.2f}'); ax[1].set(xlabel='Координата x',ylabel='Время прихода'); ax[1].legend(); ax[1].grid(alpha=.25)
        fig.tight_layout(); fig.savefig(out,dpi=150); plt.close(fig)
    return result
