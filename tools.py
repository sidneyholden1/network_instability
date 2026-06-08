"""
Helper functions for the network instability solver.

  critical_k_R    — critical wavenumber and control parameter
  solve_mode      — linear growth rate for a single mode
  build_ics       — construct initial condition arrays (numpy)
  project_psd     — eigenvalue projection onto PSD cone (perturbation form)
"""

import numpy as np


# ================================================================
#  CRITICAL PARAMETERS
# ================================================================
def critical_k_R(gamma, kappa, epsilon, q, niter=100):
    """
    Find (kc, Rc) by 2D Newton on P(x,y) = 0, Px(x,y) = 0.

    x = q^2 + k^2,  y = R.

    The polynomial P comes from the dispersion relation (Eq. 15)
    at lambda = 0 with vertical wavenumber q (replaces the
    hardcoded nz=1).  Setting q=1 recovers the standard result.

    Returns (kc, Rc).
    """
    ge = (1 - gamma - epsilon) / (1 + epsilon)    # gamma_epsilon

    # Polynomial coefficients: P = sum_{m,n} y_{mn} x^m y^n
    y02, y03 = q**2,            kappa
    y11, y12 = q**2 * (2 - ge), 1 + (1 - ge) * kappa
    y20, y21 = 2 * q**2,        -ge * (1 + kappa)

    def P_Py(x, y):
        t0 =                 y02 * x**2 + y03 * x**3
        t1 =       y11 * x + y12 * x**2
        t2 = y20 + y21 * x
        return t0 + t1*y + t2*y**2, t1 + 2*t2*y

    def Px_Pxy(x, y):
        t0 =       2*y02*x + 3*y03*x**2
        t1 = y11 + 2*y12*x
        t2 = y21
        return t0 + t1*y + t2*y**2, t1 + 2*t2*y

    def Pxx(x, y):
        return 2*y02 + 6*y03*x + 2*y12*y

    def update(x, y):
        p,  py  = P_Py(x, y)
        px, pxy = Px_Pxy(x, y)
        pxx     = Pxx(x, y)
        det = px*pxy - py*pxx
        dx  = (-p*pxy + px*py) / det
        dy  = (-px**2 + p*pxx) / det
        return x + dx, y + dy

    # Initial guess from kappa=0 analytic solution
    x = q**2 / ge   * (2 + ge + (2 - ge) * (1 + ge)**0.5)
    y = (q / ge)**2 * ((2 - ge) * ge + 4 * (1 + (1 + ge)**0.5))

    for _ in range(niter):
        x, y = update(x, y)

    return (x - q**2)**0.5, y # k, R


# ================================================================
#  DISPERSION RELATION
# ================================================================
def solve_mode(q, k, R, gamma, kappa, epsilon):

    asq   = q**2 + k**2
    alpha = q**2 + asq * kappa

    A00 = (1 - gamma - epsilon) / (1 + epsilon) - asq / R - 2 * q**2 / alpha
    A01 =    - 2 * k * q / alpha
    A10 =    A01 / 2
    A11 =    - 1 - asq / R - k**2 / alpha

    tr   = A00 + A11
    diff = A00 - A11

    eval_max = (tr + (diff**2 + 4 * A01 * A10)**0.5) / 2
    evec_max = np.array([eval_max - A11, A10])

    growth_rate = eval_max
    Uzz, Uzx = evec_max
    P        = - q / alpha * Uzz - k / alpha * Uzx 

    norm  = (P**2 + Uzz**2 + Uzx**2)**0.5
    if norm < 1e-30: norm = 1.0
    P    /= norm
    Uzz  /= norm
    Uzx  /= norm

    return growth_rate, (P, Uzz, Uzx)

def calculate_unstable_modes(Nx, Lx, q, R, gamma, kappa, epsilon):

    unstable_modes = []

    for nx in range(Nx):
        k = nx * 2 * np.pi / Lx
        growth_rate, evec = solve_mode(q, k, R, gamma, kappa, epsilon)
        if growth_rate > 0:
            unstable_modes.append([growth_rate, k, evec])

    unstable_modes = sorted(unstable_modes, key=lambda m: -m[0])

    return unstable_modes

# ================================================================
#  INITIAL CONDITIONS
# ================================================================
def build_IC(q, R, gamma, kappa, epsilon, Nx, Lx,
             xP, zP, xK, zK,
             num_unstable_modes=1, phi=None, amp=1e-6, seed=0):

    np.random.seed(seed)
             
    unstable_modes = calculate_unstable_modes(Nx, Lx, q, R, gamma, kappa, epsilon)
    unstable_modes = unstable_modes[:num_unstable_modes]

    p_d = np.zeros_like(xP)
    a_d = np.zeros_like(xK)
    b_d = np.zeros_like(xK)
    c_d = np.zeros_like(xK)

    for mode in unstable_modes:

        if phi=="random":
            phis = np.random.normal(0, 1, size=3)
        else:
            phis = np.zeros(3)

        k, (P, Uzz, Uzx) = mode[1:]

        p_d += amp * P   * np.cos(q * zP) * np.cos(k * (xP + phis[0]))
        c_d += amp * Uzz * np.sin(q * zP) * np.cos(k * (xK + phis[1])) 
        b_d += amp * Uzx * np.cos(q * zP) * np.sin(k * (xK + phis[2]))

    return p_d, a_d, b_d, c_d

def build_random_IC(Nz, Nx, Lx,
                    xP, zP, xK, zK,
                    amp=1e-6, seed=0):

    np.random.seed(seed)

    p_d = np.zeros_like(xP)
    a_d = np.zeros_like(xK)
    b_d = np.zeros_like(xK)
    c_d = np.zeros_like(xK)

    # Seed the lowest ~10% of modes in each direction. Floor the upper bound at
    # 2 so coarse meshes still seed at least the fundamental: without this,
    # int(0.1*Nz) < 2 (i.e. Nz < 20) gives range(1, 1) — an empty loop and a
    # silent all-zero IC that evolves as pure background.
    nq = max(int(0.1*Nz), 2)
    nk = max(int(0.1*Nx), 2)

    for qn in range(1, nq):
        for kn in range(1, nk):

            q = qn
            k = kn * 2 * np.pi / Lx

            phis = np.random.uniform(0, 2 * np.pi, 3)

            p_d += amp * np.cos(q * zP) * np.cos(k * (xP + phis[0]))
            c_d += amp * np.sin(q * zK) * np.cos(k * (xK + phis[1])) 
            b_d += amp * np.cos(q * zK) * np.sin(k * (xK + phis[2]))

    return p_d, a_d, b_d, c_d

# ================================================================
#  PSD PROJECTION  (perturbation form)
# ================================================================
def project_psd(wfunc, tol, comm):
    """
    Project K_total = [[Kxx, Kxz], [Kxz, 1+Kzz]] onto the PSD cone
    at every DOF.  Operates on perturbation variables in-place.

    Returns n_global, the number of DOFs that needed projection.
    """
    from mpi4py import MPI

    _, af, bf, cf = wfunc.subfunctions
    a      = af.dat.data       # Kxx (= total, since K0_xx = 0)
    b      = bf.dat.data       # Kxz
    c_pert = cf.dat.data       # Kzz perturbation
    c_tot  = 1.0 + c_pert      # total Kzz

    tr   = a + c_tot
    diff = a - c_tot
    disc = np.sqrt(np.maximum(diff*diff + 4.0*b*b, 0.0))
    lam1 = 0.5*(tr - disc)
    lam2 = 0.5*(tr + disc)

    need = lam1 < tol
    n_loc  = int(np.sum(need))
    n_glob = comm.allreduce(n_loc, op=MPI.SUM)

    if n_glob == 0:
        return 0

    if n_loc == 0:
        return n_glob

    # Both eigenvalues below tol -> K = tol * I
    both = need & (lam2 < tol)
    if np.any(both):
        a[both] = tol
        b[both] = 0.0
        c_pert[both] = tol - 1.0

    # Only lam1 below tol -> eigenvalue surgery
    one = need & (lam2 >= tol)
    if np.any(one):
        l1, l2 = lam1[one], lam2[one]
        ratio = (l2 - tol) / (l2 - l1)
        a[one]      = tol + ratio*(a[one] - l1)
        b[one]      = ratio * b[one]
        c_pert[one] = (tol + ratio*(c_tot[one] - l1)) - 1.0

    return n_glob