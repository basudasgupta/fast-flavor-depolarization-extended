"""One simulation of the paper's set (simulations.csv): run it, judge whether it relaxes, and compare its end state with
the closed form and, optionally, with quasi-linear theory integrated in time.

  relaxed    the lepton number left on the minority side, as a fraction of its initial value, averaged over
             125 < t gamma_max < 150, is below 0.15 in magnitude. The paper averages this residual over the seeds of a
             simulation (column `seeds`); run each seed and average.
  end state  p(v) = <M(v)>/G(v) over the same window, on Nv_cmp velocity bins (256, or 512 for a minority peak of
             width 0.05 or less); compared on the majority side by the G-weighted rms deviation and by the misplaced
             fraction f = (1/2) int G |p_model - p| / int G (1 - p).

Usage:  python3 run.py ID [--seed N] [--qlt]
Run times range from minutes to several hours per seed (the longest, G5-G7, on 2688-2816 velocity bins).
Writes output/ID_sN.npz in the current folder."""
import sys, os, csv, time, argparse, numpy as np
import fastflavor as ff, distributions

T0, T1, CUT = 125., 150., 0.15                 # judging window in units of 1/gamma_max; relaxed if |residual| < CUT


def rebin(a, n):
    """Cell means of a (uniform grid on [-1, 1]) on n cells."""
    be = np.linspace(-1, 1, len(a) + 1); e = np.linspace(-1, 1, n + 1)
    return np.diff(np.interp(e, be, np.r_[0, np.cumsum(a)*2/len(a)]))*n/2


def judge(t, M, G, gmax):
    """Orient so that the majority side has G > 0. Returns the minority residual against time, its average over the
    window, the window average of the oriented lepton number, and the largest lepton-number drift up to the window's
    end as a fraction of the minority lepton number."""
    s = 1.0 if G.sum() > 0 else -1.0; Gm = s*G; mino = Gm < 0; tg = t*gmax
    res = (s*M[:, mino]).sum(1)/Gm[mino].sum(); w = (tg > T0) & (tg <= T1 + 1e-6)
    drift = np.abs((s*M[tg <= T1 + 1e-6] - Gm).sum(1)).max()/abs(Gm[mino].sum())
    return res, res[w].mean(), (s*M[w]).mean(0), drift


def compare(p_model, p, Gm, maj):
    """rms deviation and misplaced fraction f of a model profile from the simulation's, on the majority side."""
    g = Gm[maj]; d = p_model[maj] - p[maj]
    return np.sqrt((g*d*d).sum()/g.sum()), 0.5*(g*np.abs(d)).sum()/(g*(1 - p[maj])).sum()


def nv_compare(row):
    narrow = row['family'] == 'gauss' and row['p3'] != 'inf' and float(row['p3']) <= 0.05
    return min(512 if narrow else 256, int(row['Nv']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('id'); ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--qlt', action='store_true', help='also integrate quasi-linear theory for the same box')
    arg = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    row = {r['id']: r for r in csv.DictReader(open(os.path.join(here, 'simulations.csv')))}[arg.id]
    seed = arg.seed if arg.seed is not None else int(row['seeds'].split()[0])
    par = [row[p] for p in ('p1', 'p2', 'p3') if row[p]]
    L, Nx, Nv, dt, eps, gmax = float(row['L']), int(row['Nx']), int(row['Nv']), float(row['dt']), float(row['eps']), float(row['gamma_max'])
    tmax = T1/gmax; v, dv, G = distributions.G(row['family'], par, Nv)
    print(f"{arg.id} (Figs. {row['figures']}): {row['family']} {par}, L = {L:g}, {Nx} x {Nv} points, dt = {dt:g}, to t = {tmax:.0f} "
          f"(t gamma_max = 150), seed {seed}", flush=True)
    t0 = time.time()
    t, M = ff.box(G, L, Nx, dt, tmax, eps=eps, seed=seed, noise_Nv=int(row['noise_Nv'] or Nv), log_dt=max(dt, round(0.5/gmax/dt)*dt))
    res_t, res, E, drift = judge(t, M, G, gmax)
    print(f"  {time.time() - t0:.0f} s;  lepton-number drift {drift:.1e} of I_-;  minority residual over 125-150: {res:+.3f}"
          f"  -> {'relaxed' if abs(res) < CUT else 'not relaxed'}")
    n = nv_compare(row); Gm = rebin(np.sign(G.sum())*G, n); vn = ff.vgrid(n)[0]; maj = Gm > 0
    p = rebin(E, n)/np.where(Gm == 0, 1, Gm); p_cf = ff.closed_form(Gm, vn)
    out = dict(t=t, residual=res_t, v=vn, G=Gm, p_sim=p, p_closed_form=p_cf)
    print("  closed form:          rms %.4f, f %.3f" % compare(p_cf, p, Gm, maj))
    if arg.qlt:
        tq, Mq, Ks, P = ff.qlt(Gm, L, Nx, eps=eps, tmax=tmax, gmin=0.02*gmax, Kmax=20.)
        out.update(p_qlt=Mq[-1]/np.where(Gm == 0, 1, Gm), K_qlt=Ks); print("  quasi-linear theory:  rms %.4f, f %.3f" % compare(out['p_qlt'], p, Gm, maj))
    os.makedirs('output', exist_ok=True); np.savez(f'output/{arg.id}_s{seed}.npz', **out)
