"""Data of Fig. 5: one minority slice and its image on the majority side, from the closed form alone.
Run:  python3 slice_image.py     (a few seconds; writes output/slice_image.npz)"""
import os, numpy as np
import fastflavor as ff

a, Nv = 0.10, 1200; v, dv = ff.vgrid(Nv)
G = np.exp(-2*(1 - v)**2) - a            # initial lepton number
v1, v2 = -0.37, -0.27                    # the slice on the minority side

p, Phi, W, maj, src = ff.closed_form(G, v, details=True)     # W[v, v']: image on the majority side of the slice at v'
in_slice = (v[src] >= v1) & (v[src] <= v2)
image = (1 - p[maj])*W[:, in_slice].sum(1)/Phi               # the slice's share of 1 - p, on the majority side
depol = np.where(maj, 1 - p, 1.0)                            # 1 - p everywhere (p = 0 on the minority side)
held = np.abs(G[src][in_slice]).sum()*dv; moved = (G[maj]*image).sum()*dv

os.makedirs("output", exist_ok=True)
np.savez("output/slice_image.npz", v=v, G=G, slice=np.array([v1, v2]), depolarization=depol,
         v_majority=v[maj], image=image)
print(f"the slice holds {held/(-G[G < 0].sum()*dv):.3f} of the minority lepton number; its image removes {moved/held:.3f} of that")
