"""Two beams, G = a delta(v-1) - b delta(v+1): the data of Figs. 2 and 3 of the paper.
  Fig. 2  growth rate lambda(q) of a sideband on the pendulum of the mode at the band peak, from the one-period map,
          against gamma_sb - ln(1/kappa)/T; and the return fraction kappa(q), from the map and from its closed form (fastflavor.kappa).
  Fig. 3  a two-beam box of length 8 (three band modes): the main mode and its neighbor, against the prediction.
Run:  python3 twobeam.py     (two or three minutes; writes output/twobeam.npz)"""
import os, numpy as np
import fastflavor as ff

a, b = 1.0, 0.5                          # the two beams
K_main = -(a + b)                        # main mode at the band peak, k = K + a + b = 0
qs = np.linspace(0.05, 2.6, 27)          # sideband wavenumbers
L, n_main, n_side = 8.0, -2, -1          # Fig. 3: box with three band modes; main mode and its neighbor
eps_box, eps_side = 1e-2, 1e-14          # their seeds

# Fig. 2: lambda for the seed 1e-3; kappa from the seed 1e-4 (smaller seed, longer wait: kappa read off more cleanly)
q = np.linspace(1e-4, 2.6, 600); kap, gamma_sb = ff.kappa(K_main, q, a, b)
out = dict(qs=qs, q=q, kappa_theory=kap, gamma_sb=gamma_sb)
for eps in (1e-3, 1e-4):
    T, lam = ff.floquet(K_main, eps, qs, a, b)
    out[f'T_{eps:g}'], out[f'lam_{eps:g}'] = T, lam
    out[f'lam_theory_{eps:g}'] = np.where(gamma_sb > 0, gamma_sb + np.log(np.clip(kap, 1e-300, None))/T, 0)
g_lin = ff.kappa(K_main, qs, a, b)[1]                       # linear growth rate of the sideband
out['kappa_map'] = np.where(g_lin > 0, np.exp(-(g_lin - out['lam_0.0001'])*out['T_0.0001']), np.nan)

# Fig. 3: amplitudes of the main mode and its neighbor in a two-beam box
t_box, amp, Mz = ff.two_beam_box(L, n_main, n_side, eps_box, eps_side, a, b)
T_box, lam_box = ff.floquet(2*np.pi*n_main/L, eps_box, [2*np.pi*abs(n_side - n_main)/L], a, b)
gamma_sb_box = float(ff.kappa(2*np.pi*n_main/L, 2*np.pi*abs(n_side - n_main)/L, a, b)[1])
out.update(t_box=t_box, amp_main=amp[:, 0], amp_sideband=amp[:, 1], Mz=Mz, T_box=T_box, lam_box=lam_box[0], gamma_sb_box=gamma_sb_box)

os.makedirs('output', exist_ok=True)
np.savez('output/twobeam.npz', **out)
print(f"Fig. 2: period T = {out['T_0.001']:.2f} (seed 1e-3), {out['T_0.0001']:.2f} (seed 1e-4)")
print("  lambda(q), seed 1e-3:", np.round(out['lam_0.001'], 4))
print(f"Fig. 3: T = {T_box:.2f}, gamma_sb = {gamma_sb_box:.3f}, lambda = {lam_box[0]:.3f}")
