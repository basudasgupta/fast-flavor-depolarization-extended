"""The initial lepton-number distributions G(v) of the simulations (Appendix B of the paper).

  gauss   (s, a, sigma)              G = exp(-(1-v)^2/2s^2) - a exp(-(1+v)^2/2sigma^2);  sigma = inf: flat minority, -a
  gauss2  (alpha, sigma_nu, sigma_nubar)  G = g(sigma_nu) - alpha g(sigma_nubar),  g(s) = exp(-(v-1)^2/2s^2)
                                     normalized to unit integral on the velocity grid
  box     (d, v_c)                   box-shaped: G = 1 for v > v_c, -d (1-v_c)/(1+v_c) for v < v_c
  linear  (d, v_c)                   G = 2(v - v_c) for v > v_c, 2d [(1-v_c)/(1+v_c)]^2 (v - v_c) for v < v_c
  cubic   (d,)                       G = 4v^3 for v > 0, 4d v^3 for v < 0

For box, linear and cubic, d = I_-/I_+ is the depth. For box and linear the crossing v_c must lie on a bin edge.
"""
import numpy as np
from fastflavor import vgrid


def G(family, params, Nv):
    """Velocity grid v, bin width dv and initial lepton number G on Nv midpoint bins."""
    v, dv = vgrid(Nv); p = [float(x) for x in params]
    if family == 'gauss':
        s, a, sig = p
        return v, dv, np.exp(-(1 - v)**2/(2*s*s)) - a*(np.exp(-(1 + v)**2/(2*sig*sig)) if np.isfinite(sig) else 1.0)
    if family == 'gauss2':
        al, snu, snb = p
        g = lambda s: np.exp(-(v - 1)**2/(2*s*s))/(np.exp(-(v - 1)**2/(2*s*s)).sum()*dv)
        return v, dv, g(snu) - al*g(snb)
    if family == 'cubic':
        d, = p
        return v, dv, np.where(v > 0, 4*v**3, 4*d*v**3)
    d, vc = p; r = (1 - vc)/(1 + vc)
    assert abs((vc + 1)/dv - round((vc + 1)/dv)) < 1e-9, 'v_c must lie on a bin edge'
    if family == 'box':
        return v, dv, np.where(v > vc, 1.0, -d*r)
    if family == 'linear':
        return v, dv, np.where(v > vc, 2*(v - vc), 2*d*r*r*(v - vc))
    raise ValueError(family)


def depth(G, dv):
    """I_-/I_+: lepton number on the minority side over that on the majority side."""
    Ip = G[G > 0].sum()*dv; Im = -G[G < 0].sum()*dv
    return min(Ip, Im)/max(Ip, Im)
