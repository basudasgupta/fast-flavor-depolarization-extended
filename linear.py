"""Linear theory of a distribution: where it lies with respect to the window criterion, S/N_B <~ gamma/|k| <~ S.

For each wavenumber K the fastest mode Omega(K) is the eigenvalue of the linearized equation (fastflavor.unstable_mode).
  gamma_max     largest growth rate; K_pk where it is reached, k = K + G_1 the shifted wavenumber there
  gamma/|k|     of the fastest mode
  S             range of resonant velocities v_r = Re(omega)/k (omega = Omega + G_0, |v_r| <= 1) of the modes with
                gamma > gamma_max/2
  |B|           total length of the intervals of K with gamma > 0.05 gamma_max
  N_B           = L |B|/(2 pi), the number of band modes of a box of length L
In the ratios the paper uses, the window criterion reads N_B gamma/|k|S >~ 1 and gamma/|k|S <~ 1.

Usage: python3 linear.py ID [ID ...]      (IDs from simulations.csv)
"""
import sys, os, csv, numpy as np
import fastflavor as ff, distributions


def scan(G, v, dv, Ks):
    return np.array([ff.unstable_mode(G, v, dv, K) for K in Ks])


def linear(family, params, Nv=1024, Nv_coarse=256, Kmax=20., dK=0.02, NK=301):
    """Linear quantities: a coarse scan on Nv_coarse bins locates the band, a fine scan of NK points on Nv bins resolves it."""
    vc, dvc, Gc = distributions.G(family, params, Nv_coarse)
    Kc = np.arange(-Kmax, Kmax + dK/2, dK); gc = scan(Gc, vc, dvc, Kc).imag
    v, dv, G = distributions.G(family, params, Nv); G0, G1 = G.sum()*dv, (v*G).sum()*dv
    band = Kc[gc > 0.05*gc.max()]
    lo, hi = band.min(), band.max(); pad = max(0.08*(hi - lo), 3*dK)
    Ks = np.linspace(max(lo - pad, -Kmax), min(hi + pad, Kmax), NK); Om = scan(G, v, dv, Ks); g = Om.imag
    i = np.argmax(g); k = Ks + G1; vr = (Om.real + G0)/k
    half = (g > 0.5*g[i]) & (np.abs(vr) <= 1)
    B = (g > 0.05*g[i]).sum()*(Ks[1] - Ks[0])
    return dict(gmax=g[i], Kpk=Ks[i], gk=g[i]/abs(k[i]), S=vr[half].max() - vr[half].min(), B=B, depth=distributions.depth(G, dv))


if __name__ == '__main__':
    sims = {r['id']: r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'simulations.csv')))}
    for sid in sys.argv[1:]:
        r = sims[sid]; q = linear(r['family'], [r[p] for p in ('p1', 'p2', 'p3') if r[p]])
        NB = float(r['L'])*q['B']/(2*np.pi); x = q['gk']/q['S']
        print(f"{sid}: gamma_max {q['gmax']:.4g}, gamma/|k| {q['gk']:.3g}, S {q['S']:.3g}, |B| {q['B']:.3g}, I-/I+ {q['depth']:.3g};"
              f"  gamma/|k|S {x:.3g}, N_B {NB:.3g}, N_B gamma/|k|S {NB*x:.3g}")
