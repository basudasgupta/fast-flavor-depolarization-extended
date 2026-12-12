"""Fast flavor conversion in one dimension: the code behind the Letter "Why Fast Flavor Waves Depolarize" and its
companion paper "Fast Flavor Conversion: Pendulum Breakup, Depolarization Window, and End State".
Units: mu = sqrt(2) G_F n_nu = 1. Requires numpy and scipy.

A flavor vector P(x, v, t) obeys   (d/dt + v d/dx) P = (P_0 - v P_1) x P,   P_n = int dv v^n P.
Its third component, M, is the lepton number; initially M = G(v) and the transverse part is small noise.

  box            continuum box simulation of this equation
  unstable_mode  linear theory: complex frequency Omega of the box mode K
  qlt            quasi-linear theory integrated in time
  resonant_modes the mode resonant at each velocity
  closed_form    end state from the initial G alone
  empirical      the (1 + x^2)^(-1/2) shape of Xiong et al. (2023)
  two_beam_box   box simulation for two beams, G = a delta(v-1) - b delta(v+1)
  pendulum       the two-beam pendulum of one mode: its period
  floquet        growth rate of a sideband on the two-beam pendulum
  kappa          return fraction of a sideband, and its linear growth rate

All velocity integrals are midpoint sums on the grid v, dv = vgrid(Nv).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def vgrid(Nv):
    """Midpoints of Nv equal bins on [-1, 1], and the bin width."""
    dv = 2.0/Nv
    return -1 + (np.arange(Nv) + 0.5)*dv, dv


# ------------------------------------------------------------------------------------------------------------
# 1. Continuum box: second-order (Strang) split step
# ------------------------------------------------------------------------------------------------------------
def _rotate(X, Y, Z, Hx, Hy, Hz, dt):
    """Rotate the vectors (X, Y, Z) about (Hx, Hy, Hz) by the angle |H| dt: the exact solution of dP/dt = H x P."""
    h = np.sqrt(Hx*Hx + Hy*Hy + Hz*Hz) + 1e-300; nx, ny, nz = Hx/h, Hy/h, Hz/h; th = h*dt
    c = np.cos(th); s = np.sin(th); d = (nx*X + ny*Y + nz*Z)*(1 - c)
    return (X*c + (ny*Z - nz*Y)*s + nx*d, Y*c + (nz*X - nx*Z)*s + ny*d, Z*c + (nx*Y - ny*X)*s + nz*d)


def _field(X, Y, Z, v, dv):
    """H = P_0 - v P_1 at every x (rows) and v (columns), component by component."""
    return [(C.sum(1)*dv)[:, None] - ((C*v[None, :]).sum(1)*dv)[:, None]*v[None, :] for C in (X, Y, Z)]


def box(G, L, Nx, dt, tmax, eps=1e-6, seed=1, noise_Nv=None, log_dt=1.0):
    """Periodic box of length L with Nx points in x; G is the initial lepton number on vgrid(len(G)).

    One step: streaming over dt/2, exact in Fourier space (x -> x + v dt/2); precession over dt, an exact rotation
    about the field of the state advanced by dt/2; streaming over dt/2; then |P| = |G| is restored. The two
    half-streams of consecutive steps are merged into one. The seed is Gaussian noise of relative size eps in the
    two transverse components, drawn on Nx x noise_Nv points and constant within a noise bin, so that runs with
    more velocity bins start from the same realization.

    Returns t and M, with M[i, j] the box average of the lepton number at time t[i] and velocity v[j]."""
    Nv = len(G); v, dv = vgrid(Nv); aG = np.abs(G)
    noise_Nv = noise_Nv or Nv; r = Nv//noise_Nv; assert r*noise_Nv == Nv
    K = 2*np.pi*np.fft.rfftfreq(Nx, d=L/Nx)
    stream = lambda C, tau: np.fft.irfft(np.fft.rfft(C, axis=0)*np.exp(-1j*K[:, None]*v[None, :]*tau), n=Nx, axis=0)
    rng = np.random.default_rng(seed)
    nX = np.repeat(rng.normal(size=(Nx, noise_Nv)), r, axis=1); nY = np.repeat(rng.normal(size=(Nx, noise_Nv)), r, axis=1)
    X = eps*aG[None, :]*nX; Y = eps*aG[None, :]*nY; Z = np.sign(G)[None, :]*np.sqrt(G[None, :]**2 - X*X - Y*Y)
    X, Y, Z = (stream(C, dt/2) for C in (X, Y, Z))             # first half-stream (does not change box averages)
    full = np.exp(-1j*K[:, None]*v[None, :]*dt)
    ts, Ms = [0.], [Z.mean(0)]; nlog = int(round(log_dt/dt)); nsteps = int(round(tmax/dt))
    for step in range(1, nsteps + 1):
        Xm, Ym, Zm = _rotate(X, Y, Z, *_field(X, Y, Z, v, dv), dt/2)
        X, Y, Z = _rotate(X, Y, Z, *_field(Xm, Ym, Zm, v, dv), dt)
        X, Y, Z = (np.fft.irfft(np.fft.rfft(C, axis=0)*full, n=Nx, axis=0) for C in (X, Y, Z))
        rr = aG[None, :]/np.sqrt(X*X + Y*Y + Z*Z); X *= rr; Y *= rr; Z *= rr
        if step % nlog == 0: ts.append(step*dt); Ms.append(Z.mean(0))
    return np.array(ts), np.array(Ms)


# ------------------------------------------------------------------------------------------------------------
# 2. Linear theory and quasi-linear theory
# ------------------------------------------------------------------------------------------------------------
def unstable_mode(M, v, dv, K):
    """Complex frequency Omega of the fastest-growing mode e^{i(Kx - Omega t)} about the distribution M(v):
    the eigenvalue of largest imaginary part of the linearized equation on the velocity grid."""
    M0 = M.sum()*dv; M1 = (v*M).sum()*dv
    A = np.diag(M0 - v*M1 - v*K) - M[:, None]*(1 - np.outer(v, v))*dv
    Om = -np.linalg.eigvals(A)
    return Om[np.argmax(Om.imag)]


def _dispersion(Om, K, M, v, dv):
    """f(Omega) = (I_0 - 1)(I_2 + 1) - I_1^2 with I_n = int dv v^n M/(omega - k v), and df/dOmega;
    omega = Omega + M_0 and k = K + M_1 are the shifted frequency and wavenumber."""
    den = (Om + M.sum()*dv) - v*(K + (v*M).sum()*dv)
    I = [(dv*v**n*M/den).sum() for n in range(3)]; dI = [-(dv*v**n*M/den**2).sum() for n in range(3)]
    return (I[0] - 1)*(I[2] + 1) - I[1]**2, dI[0]*(I[2] + 1) + (I[0] - 1)*dI[2] - 2*I[1]*dI[1]


def _newton(Om, K, M, v, dv, it=30):
    for _ in range(it):
        f, fp = _dispersion(Om, K, M, v, dv); step = f/fp; Om = Om - step
        if abs(step) < 1e-12: break
    return Om


def qlt(G, L, Nx, eps=1e-6, tmax=900., gmin=2e-4, cfl=0.1, reanchor=40, log_dt=0.5, Kmax=1.6):
    """Quasi-linear theory for the box of length L, started from the seed power of box(G, L, Nx, eps=eps):

        dM/dt = -Gamma(v) M,   Gamma = sum_K P_K |1 - Omega_K v/K|^2 gamma_K/((omega_R - k v)^2 + gamma_K^2),
        dP_K/dt = 2 gamma_K P_K,

    with the Lorentzian averaged over each velocity bin. The sum is over the box modes K = 2 pi n/L that are
    unstable at the start, 0 < |K| <= Kmax. Omega_K follows the evolving M(v, t) by Newton's method on the
    dispersion relation, with a fresh eigenvalue solve every `reanchor` steps. A mode is switched off once
    gamma_K < gmin.

    Returns t, M (M[i, j] at time t[i], velocity v[j]), the wavenumbers K and their final powers P."""
    Nv = len(G); v, dv = vgrid(Nv); M = G.copy(); vlo, vhi = v - dv/2, v + dv/2
    nmax = int(Kmax*L/(2*np.pi)); Kall = 2*np.pi*np.arange(-nmax, nmax + 1)/L; Kall = Kall[Kall != 0]   # K = 0: no resonance
    Om = np.array([unstable_mode(M, v, dv, K) for K in Kall]); sel = Om.imag > gmin; Ks, Om = Kall[sel], Om[sel]
    P = np.full(len(Ks), 2*eps**2*dv*(dv*(G**2).sum())/Nx); active = np.ones(len(Ks), bool)
    t, step, ts, Ms, next_log = 0., 0, [0.], [M.copy()], log_dt
    while t < tmax and active.any():
        if step % reanchor == 0:
            for j in np.where(active)[0]: Om[j] = unstable_mode(M, v, dv, Ks[j])
        M0 = M.sum()*dv; M1 = (v*M).sum()*dv; Gam = np.zeros(Nv); gam = np.zeros(len(Ks))
        for j in np.where(active)[0]:
            with np.errstate(all='ignore'): On = _newton(Om[j], Ks[j], M, v, dv)
            if (not np.isfinite(On)) or abs(On - Om[j]) > 0.02 or On.imag < 0.5*Om[j].imag - 0.01:
                On = unstable_mode(M, v, dv, Ks[j])               # Newton left the root: solve afresh
            Om[j] = On; g = On.imag
            if g <= gmin: active[j] = False; continue
            gam[j] = g; wR = On.real + M0; k = Ks[j] + M1
            lorentz = (np.arctan((k*vhi - wR)/g) - np.arctan((k*vlo - wR)/g))/(k*dv)     # bin average
            Gam += lorentz*np.abs(1 - On*v/Ks[j])**2*P[j]
        if not active.any(): break
        dt = min(1.0, cfl*0.1/max(2*gam.max(), 1e-12), cfl*0.05/max(Gam.max(), 1e-12))
        M = M*np.exp(-Gam*dt); P = P*np.exp(2*gam*dt); t += dt; step += 1
        if t >= next_log: ts.append(t); Ms.append(M.copy()); next_log += log_dt
    ts.append(t); Ms.append(M.copy())
    return np.array(ts), np.array(Ms), Ks, P


# ------------------------------------------------------------------------------------------------------------
# 3. Closed form for the end state, and the empirical shape
# ------------------------------------------------------------------------------------------------------------
def _principal_values(G, v):
    """J_n(v') = PV int dv v^n G(v)/(v' - v) for n = 0, 1, 2, at the grid points (midpoint rule, v = v' left out)."""
    dv = v[1] - v[0]; den = v[:, None] - v[None, :]; np.fill_diagonal(den, np.inf)
    return [((G*v**n)[None, :]/den).sum(1)*dv for n in (0, 1, 2)]


def resonant_modes(G, v):
    """The mode resonant at each velocity v', in the limit gamma << |k|, from the initial G.

    The dispersion relation at omega = k v' is the quadratic k = [J_0 - J_2 +- sqrt((J_0 + J_2)^2 - 4 J_1^2)]/2;
    a negative discriminant is set to zero, and of the two roots we take the one of larger |k|. Then
    Omega = k v' - G_0 and K = k - G_1. Returns k, Omega/K, and whether at least one of the two roots grows
    (its growth rate from the residue of the resonance, gamma = -Im eps / (d Re eps / d Omega))."""
    dv = v[1] - v[0]; G0 = G.sum()*dv; G1 = (v*G).sum()*dv
    J0, J1, J2 = _principal_values(G, v); dJ0, dJ1 = np.gradient(J0, dv), np.gradient(J1, dv)
    disc = np.maximum((J0 + J2)**2 - 4*J1**2, 0.); root = {}
    for s in (+1, -1):
        k = ((J0 - J2) + s*np.sqrt(disc))/2; OmK = (k*v - G0)/(k - G1)
        im_eps = np.pi*G/np.abs(k)*(1 - v*OmK); dre_eps = -dJ0/k**2 + (dJ1/k**2)*OmK + J1/(k*(k - G1))
        root[s] = (k, OmK, -im_eps/dre_eps > 0)
    minus = np.abs(root[-1][0]) > np.abs(root[+1][0])
    return np.where(minus, root[-1][0], root[+1][0]), np.where(minus, root[-1][1], root[+1][1]), root[+1][2] | root[-1][2]


def closed_form(G, v, details=False):
    """Depolarization profile p(v) = (final lepton number)/G, from G alone.

    The side with less lepton number (minority) is emptied, p = 0. On the majority side p = exp(-c Phi), with

        Phi(v) = int_minority dv' |G(v')|/N(v') B(v, v')/(v - v')^2,    B = (1 - v Omega/K)^2,
        N(v')  = int_majority du G(u) B(u, v')/(u - v')^2,

    Omega/K those of the mode resonant at v', and c fixed by lepton-number conservation (c = 1 to first order).
    With details=True also returns Phi and the matrix W[v, v'] = B/(v - v')^2 |G(v')|/N(v') dv' of slice images."""
    dv = v[1] - v[0]; Ip = G[G > 0].sum()*dv; Im = -G[G < 0].sum()*dv
    Gm = G if Im < Ip else -G                                  # orient: the minority side is where Gm < 0
    maj = Gm > 0; k, OmK, grows = resonant_modes(Gm, v); src = (Gm < 0) & grows
    V, Vp = np.meshgrid(v[maj], v[src], indexing='ij')
    W = (1 - V*OmK[src][None, :])**2/(V - Vp)**2
    N = (Gm[maj][:, None]*W).sum(0)*dv
    W = W*(np.abs(Gm[src])/N)[None, :]*dv; Phi = W.sum(1)
    c = brentq(lambda c: (Gm[maj]*(1 - np.exp(-c*Phi))).sum()*dv - min(Ip, Im), 1e-8, 1e8)
    p = np.zeros_like(v); p[maj] = np.exp(-c*Phi)
    return (p, Phi, W, maj, src) if details else p


def empirical(G, v):
    """Shape of Xiong et al. (2023): minority side emptied; majority side 1 - p = (1 + x^2)^(-1/2) with
    x = |v - v_c|/w, v_c the crossing, and the width w fixed by lepton-number conservation."""
    dv = v[1] - v[0]; Ip = G[G > 0].sum()*dv; Im = -G[G < 0].sum()*dv; Gm = G if Im < Ip else -G; maj = Gm > 0
    i = np.where(np.sign(Gm[1:]) != np.sign(Gm[:-1]))[0][0]; vc = v[i] - Gm[i]*(v[i+1] - v[i])/(Gm[i+1] - Gm[i])
    h = lambda x: (x*x + 1)**-0.5; x = np.abs(v - vc)
    w = brentq(lambda w: (Gm[maj]*h(x[maj]/w)).sum()*dv - min(Ip, Im), 1e-6, 1e3)
    p = np.zeros_like(v); p[maj] = 1 - h(x[maj]/w)
    return p


# ------------------------------------------------------------------------------------------------------------
# 4. Two beams: box, pendulum and its sidebands
# ------------------------------------------------------------------------------------------------------------
def two_beam_box(L, n_main, n_side, eps, eps_side, a=1.0, b=0.5, dx=0.05, dt=0.005, tmax=40., log_dt=0.05):
    """Two beams A (v = +1, length a) and B (v = -1, length b) in a periodic box, with the mode n_main seeded at
    eps and its neighbor n_side at eps_side (wavenumbers 2 pi n/L). Split step: half-step streaming exact in
    Fourier space, precession of both beams about A + B (an exact rotation by 2|A + B| dt), half-step streaming.

    Returns t, the amplitudes |A_perp| of the modes (n_main, n_side, 2 n_main - n_side), and <B_z>/(-b)."""
    Nx = int(round(L/dx)); dx = L/Nx; x = np.arange(Nx)*dx; K = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
    Km, Ks = 2*np.pi*n_main/L, 2*np.pi*n_side/L
    A = np.zeros((Nx, 3)); B = np.zeros((Nx, 3))
    A[:, 0] = eps*a*np.cos(Km*x) + eps_side*a*np.cos(Ks*x); A[:, 1] = eps*a*np.sin(Km*x) + eps_side*a*np.sin(Ks*x)
    A[:, 2] = np.sqrt(a*a - (A[:, :2]**2).sum(1)); B[:, 2] = -b
    hA = np.exp(-1j*K*dt/2)[:, None]; hB = np.exp(+1j*K*dt/2)[:, None]
    stream = lambda V, h: np.real(np.fft.ifft(np.fft.fft(V, axis=0)*h, axis=0))
    def rotate(V, S, tau):
        s = np.linalg.norm(S, axis=1, keepdims=True); n = S/np.maximum(s, 1e-300); c, si = np.cos(2*s*tau), np.sin(2*s*tau)
        return V*c + np.cross(n, V)*si + n*np.sum(n*V, axis=1, keepdims=True)*(1 - c)
    nlog = max(1, int(round(log_dt/dt))); modes = [n_main, n_side, 2*n_main - n_side]; ts, amp, bz = [], [], []
    for i in range(int(round(tmax/dt))):
        A = stream(A, hA); B = stream(B, hB); S = A + B; A = rotate(A, S, dt); B = S - A; A = stream(A, hA); B = stream(B, hB)
        A *= (a/np.linalg.norm(A, axis=1))[:, None]; B *= (b/np.linalg.norm(B, axis=1))[:, None]
        if (i + 1) % nlog == 0:
            psi = np.fft.fft(A[:, 0] + 1j*A[:, 1])/Nx
            ts.append((i + 1)*dt); amp.append([abs(psi[n % Nx]) for n in modes]); bz.append(B[:, 2].mean()/(-b))
    return np.array(ts), np.array(amp), np.array(bz)


_cross = lambda u: np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])     # (u x) as a matrix


def _pendulum_rhs(t, y, K, a, b):
    """One mode of wavenumber K, in axes rotating with K x: dA/dt = (2B - K e3) x A, dB/dt = (2A + K e3) x B."""
    e3 = np.array([0, 0, 1.]); A, B = y[:3], y[3:]
    return np.concatenate([np.cross(2*B - K*e3, A), np.cross(2*A + K*e3, B)])


def pendulum(K, eps, a=1.0, b=0.5, tmax=400.):
    """The two-beam pendulum of the mode K seeded at eps: its period T and its state at a swing."""
    y0 = np.array([eps, 0, np.sqrt(a*a - eps*eps), 0, 0, -b])
    sol = solve_ivp(_pendulum_rhs, (0, tmax), y0, args=(K, a, b), rtol=1e-12, atol=1e-14, dense_output=True, max_step=0.05)
    t = np.linspace(0, tmax, int(tmax*200)); Az = sol.sol(t)[2]
    swings = t[[i for i in range(1, len(t) - 1) if Az[i] < Az[i-1] and Az[i] <= Az[i+1] and Az[i] < 0.5*a]]
    return swings[2] - swings[1], sol.sol(swings[1])


def floquet(K, eps, qs, a=1.0, b=0.5):
    """Growth rate lambda(q), averaged over one period, of a sideband pair K +- q on the pendulum of the mode K.

    The pendulum and the 6 x 6 linear equation for the perturbation are integrated over one period T, starting at
    a swing. After the rotation of the transverse axes accumulated over the period is removed, the eigenvalues of
    this one-period map give lambda = ln(largest modulus)/T. Returns T and lambda at each q."""
    e3 = np.array([0, 0, 1.]); T, y1 = pendulum(K, eps, a, b)
    def rhs(t, Y, q):
        y = Y[:6].real; A, B = y[:3], y[3:]; W = Y[6:].reshape(6, 6); J = np.zeros((6, 6), dtype=complex)
        J[:3, :3] = -1j*q*np.eye(3) + _cross(2*B - K*e3); J[:3, 3:] = -2*_cross(A)
        J[3:, 3:] = +1j*q*np.eye(3) + _cross(2*A + K*e3); J[3:, :3] = -2*_cross(B)
        return np.concatenate([_pendulum_rhs(t, y, K, a, b).astype(complex), (J @ W).ravel()])
    lam = []
    for q in qs:
        Y0 = np.concatenate([y1.astype(complex), np.eye(6, dtype=complex).ravel()])
        s = solve_ivp(rhs, (0, T), Y0, args=(q,), rtol=1e-10, atol=1e-12, max_step=0.05)
        yT = s.y[:6, -1].real; Mono = s.y[6:, -1].reshape(6, 6)
        phi = np.angle(yT[0] + 1j*yT[1]) - np.angle(y1[0] + 1j*y1[1]); c, si = np.cos(-phi), np.sin(-phi)
        R = np.zeros((6, 6)); R[:3, :3] = R[3:, 3:] = [[c, -si, 0], [si, c, 0], [0, 0, 1.]]
        lam.append(np.log(np.max(np.abs(np.linalg.eigvals(R @ Mono))))/T)
    return T, np.array(lam)


def kappa(K, q, a=1.0, b=0.5):
    """Return fraction of the faster sideband of the mode K, and that sideband's linear growth rate gamma_sb.

    A mode has k = K + a + b = 2 sqrt(ab) cos(theta) and gamma = 2 sqrt(ab) sin(theta);
    kappa = sin^2[(theta_K - theta_s)/2]/sin^2[(theta_K + theta_s)/2]."""
    g = lambda k: np.sqrt(np.maximum(0, 4*a*b - k*k)); th = lambda k: np.arccos(np.clip(k/(2*np.sqrt(a*b)), -1, 1))
    k = K + a + b; ks = np.where(g(k + q) >= g(k - q), k + q, k - q)
    return np.sin((th(k) - th(ks))/2)**2/np.sin((th(k) + th(ks))/2)**2, np.maximum(g(k + q), g(k - q))
