# Code for "Fast Flavor Conversion: Pendulum Breakup, Depolarization Window, and End State"

B. Dasgupta, arXiv:2612.20102 [hep-ph]. The companion Letter, arXiv:2612.20101, has its own code at
https://github.com/basudasgupta/fast-flavor-depolarization.

The Python code that computes the data of the paper: the two beams of Figs. 2 and 3, the closed form of Fig. 5, and the
simulations that the text names or that Figs. 6 and 7 show (Figs. 4, 8 and 9 show these among the others of the set).
Fig. 1 is a schematic. Units: mu = sqrt(2) G_F n_nu = 1.

Requirements: Python 3 with numpy and scipy (tested with numpy 2.0 and scipy 1.13).

| file | what it is |
|---|---|
| `fastflavor.py` | all the physics: box solvers, linear and quasi-linear theory, the closed form, two beams |
| `distributions.py` | the initial distributions G(v) of the simulations (Appendix B) |
| `simulations.csv` | the inputs of the simulations named in the paper (G1-G7, B1-B5, L1, C1) and of the two of Figs. 6-7 |
| `run.py` | runs one of them, judges whether it relaxes, and compares its end state with the closed form and quasi-linear theory |
| `linear.py` | linear theory of a distribution: gamma_max, gamma/\|k\|, S, \|B\|, and N_B for a box, i.e., where it lies with respect to the window criterion |
| `twobeam.py` | the data of Figs. 2 and 3 (two or three minutes) |
| `slice_image.py` | the data of Fig. 5: one minority slice and its image, from the closed form (a few seconds) |

## Running a simulation

    python3 run.py G4            # or B2, a0.05, ...;  --seed N for another realization of the seed noise
    python3 run.py L1 --qlt      # also integrates quasi-linear theory for the same box
    python3 linear.py G4         # about three minutes

Each row of `simulations.csv` gives the distribution (`family` and parameters `p1`-`p3`, as in `distributions.py`),
the box length `L`, the points `Nx` in x and `Nv` in v, the velocity bins `noise_Nv` on which the seed noise is drawn
(empty: all `Nv` bins), the time step `dt`, the relative size `eps` of the seed noise, the seeds the paper averages
over, and `gamma_max`, the largest growth rate, which sets the end of the run, t gamma_max = 150. L and dt are given to
six figures, gamma_max to four. `figures` lists the figures that show the simulation; `note` records that the paper ran
G2's two seeds on 1024 and 512 velocity bins (`run.py` uses `Nv` for both).

`run.py` prints the minority residual averaged over 125 < t gamma_max < 150 (relaxed if below 0.15 in magnitude, averaged over the seeds), and for the end state the rms deviation and the misplaced
fraction f of the closed form (and of quasi-linear theory) from the simulation; it saves the residual against time
and the profiles p(v) in `output/`. Run times range from minutes to several hours per seed (the longest, G5-G7, on 2688-2816
velocity bins).

With the seeds and `noise_Nv` of the table, a run starts from the same seed noise as the paper's. For four runs we
checked this: the minority residuals of L1, G3, C1 and a0.05 (seed 1) come out as -0.089, -0.374, -0.243 and -0.031, as
in the paper. G5-G7 and a0.01, whose noise the paper drew on 512 points in x and Fourier-interpolated to Nx = 768 and
1200, and the second seed of G2, which the paper ran on 512 velocity bins, start from another realization of the noise,
so their results differ from the paper's in detail.

`linear.py` computes the linear quantities of Tables II and III from a scan over the box modes. For G5-G7 the paper's
values come from the continuum dispersion relation, so the scan may differ from them.

Fig. 7 shows the first realization of a0.05 on 128 velocity bins, averaged over 250 < t < 400; that calculation is
`fig3.py` of the Letter's code, https://github.com/basudasgupta/fast-flavor-depolarization.

## What `fastflavor.py` contains

- `box`: the continuum box. It solves (d/dt + v d/dx) P = (P_0 - v P_1) x P by a second-order (Strang) split step:
  streaming exactly in Fourier space (`numpy.fft`), precession as an exact rotation about the field at the midpoint
  of the step, and the length of each flavor vector restored after each step.
- `unstable_mode`: the complex frequency of a box mode, from the eigenvalues of the linearized equation on the
  velocity grid (`numpy.linalg.eigvals`).
- `qlt`: quasi-linear theory integrated in time for the unstable box modes, each frequency followed by Newton's
  method on the dispersion relation.
- `closed_form`: the depolarization profile p(v) from the initial G(v) alone; `resonant_modes` gives the mode
  resonant at each velocity. `empirical`: the shape of Xiong et al. (2023).
- `two_beam_box`, `pendulum`, `floquet`, `kappa`: two beams. The box; the pendulum of one mode and its period; the
  period-averaged growth rate of a sideband from the one-period map (`scipy.integrate.solve_ivp`); the return
  fraction.

## License

MIT; see `LICENSE`.
