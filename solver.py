"""
Network instability — DG1-SIPG, perturbation form, fixed z-BCs.
======================================================================
Usage:  mpirun -np 64 python solver.py

Checkpointing:
- Writes <outdir>/checkpoint.h5 every `checkpoint_every` time units.
- On startup, if a checkpoint exists in outdir, loads (w, t, dt, step,
  next_save) from it and resumes.
- On resume, diagnostics.csv and fields.pvd are trimmed so that any
  output past the checkpoint is discarded.  Final on-disk state after
  arbitrary crashes + restarts is identical to a single continuous run.
- If no checkpoint exists, starts fresh from random ICs.
"""

from firedrake import *
from firedrake.output import VTKFile
from mpi4py import MPI
from firedrake.petsc import PETSc
import numpy as np
import os, csv, time as wallclock
import xml.etree.ElementTree as ET

from config import *
from tools import *

comm = COMM_WORLD
rank = comm.rank

# checkpoint_every may or may not be in config.py — fall back if missing
try:
    checkpoint_every
except NameError:
    checkpoint_every = 10.0  # time units

# ================================================================
#  JOB INFO
# ================================================================
job_id   = os.environ.get("SLURM_JOB_ID", "—")
job_name = os.environ.get("SLURM_JOB_NAME", "—")
node     = os.environ.get("SLURMD_NODENAME",
                          os.environ.get("HOSTNAME", "—"))
nprocs   = comm.size

PETSc.Sys.Print("=" * 72)
PETSc.Sys.Print(f"  Network instability  —  DG1-SIPG, perturbation form")
PETSc.Sys.Print(f"  job {job_id} ({job_name}) on {node}  |  {nprocs} MPI ranks")
PETSc.Sys.Print("=" * 72)
PETSc.Sys.Print(f"  gamma={gamma}, kappa={kappa}, q={q}")
PETSc.Sys.Print(f"  kc={kc:.4f}, Rc={Rc:.4f}, R={R:.2f} ({C_super}*Rc)")
PETSc.Sys.Print(f"  eta={eta:.6f}, Lx={Lx:.4f}, Lz={Lz:.4f}")
PETSc.Sys.Print(f"  Mesh: {Nx}x{Nz} quads, sigma_ip={sigma_ip}")
PETSc.Sys.Print(f"  checkpoint_every={checkpoint_every} t-units")
PETSc.Sys.Print("=" * 72)

os.makedirs(outdir, exist_ok=True)
ckpt_path = f"{outdir}/checkpoint.h5"
resume = os.path.exists(ckpt_path)

# ================================================================
#  MESH  &  SPACES
# ================================================================
if resume:
    PETSc.Sys.Print(f"  Found checkpoint {ckpt_path}, loading mesh...")
    with CheckpointFile(ckpt_path, "r") as cp:
        mesh = cp.load_mesh("primal_mesh")
else:
    mesh = PeriodicRectangleMesh(Nx, Nz, Lx, Lz,
                                 direction="x", quadrilateral=True,
                                 name="primal_mesh")

V_p = FunctionSpace(mesh, "CG", 1)
V_K = FunctionSpace(mesh, "DG", 1)
Z   = V_p * V_K * V_K * V_K

PETSc.Sys.Print(f"  DOFs: {Z.dim()}")

# ================================================================
#  FIELDS
# ================================================================
w     = Function(Z, name="state")
w_old = Function(Z, name="state_old")

p_, Kxx_, Kxz_, Kzz_ = split(w)
po_, Ko_xx, Ko_xz, Ko_zz = split(w_old)
q_, Bxx, Bxz, Bzz = TestFunctions(Z)

xc, zc = SpatialCoordinate(mesh)

# ================================================================
#  PHYSICS  (perturbation form)
# ================================================================
Gamma0 = as_vector([Constant(0.0), Constant(-1.0)])
g = Gamma0 + grad(p_)

KK_total = Kxx_**2 + 2.0*Kxz_**2 + (1.0 + Kzz_)**2
f_K = ((KK_total + Constant(epsilon)) / Constant(1.0 + epsilon)) \
      ** Constant((gamma - 2.0) / 2.0)

M_total = as_tensor([[Kxx_ + Constant(kappa), Kxz_],
                     [Kxz_, 1.0 + Kzz_ + Constant(kappa)]])
K_pert  = as_tensor([[Kxx_, Kxz_], [Kxz_, Kzz_]])
flux_p  = dot(M_total, grad(p_)) + dot(K_pert, Gamma0)

# ================================================================
#  WEAK FORM
# ================================================================
dt_c  = Constant(dt_init)
eta_c = Constant(eta)
sig_c = Constant(sigma_ip)
n_F   = FacetNormal(mesh)
h_F   = avg(CellVolume(mesh)) / FacetArea(mesh)
h_bdy = Constant(Lz / Nz)

F_p = inner(flux_p, grad(q_)) * dx + Constant(1e-8)*p_*q_*dx

def K_res(Kn, Ko, driving, metabolic, B, g_D=None):
    res = ( (Kn - Ko) / dt_c * B * dx
        - driving * B * dx
        + metabolic * B * dx )
    res += eta_c * inner(grad(Kn), grad(B)) * dx
    res -= eta_c * inner(avg(grad(Kn)), jump(B, n_F)) * dS
    res -= eta_c * inner(avg(grad(B)),  jump(Kn, n_F)) * dS
    res += eta_c * sig_c / h_F * jump(Kn) * jump(B) * dS
    if g_D is not None:
        res -= eta_c * dot(grad(Kn), n_F) * B * ds
        res -= eta_c * dot(grad(B), n_F) * (Kn - g_D) * ds
        res += eta_c * sig_c / h_bdy * (Kn - g_D) * B * ds
    return res

F = ( F_p
    + K_res(Kxx_, Ko_xx, g[0]*g[0], f_K*Kxx_,       Bxx, g_D=Constant(0.0))
    + K_res(Kxz_, Ko_xz, g[0]*g[1], f_K*Kxz_,       Bxz)
    + K_res(Kzz_, Ko_zz, g[1]*g[1], f_K*(1.0+Kzz_), Bzz, g_D=Constant(0.0)) )

# ================================================================
#  INITIAL CONDITIONS  OR  RESUME
# ================================================================
if resume:
    with CheckpointFile(ckpt_path, "r") as cp:
        w_loaded = cp.load_function(mesh, "state")
        t        = float(cp.get_attr("/", "t"))
        dt_val   = float(cp.get_attr("/", "dt"))
        step     = int(cp.get_attr("/", "step"))
        next_save = float(cp.get_attr("/", "next_save"))
    w.assign(w_loaded)
    w_old.assign(w)
    PETSc.Sys.Print(f"  Resumed from t={t:.4f}, step={step}, dt={dt_val:.3e}")
else:
    p_f, Kxx_f, Kxz_f, Kzz_f = w.subfunctions
    xK = Function(V_K).interpolate(xc).dat.data_ro.copy()
    zK = Function(V_K).interpolate(zc).dat.data_ro.copy()
    xP = Function(V_p).interpolate(xc).dat.data_ro.copy()
    zP = Function(V_p).interpolate(zc).dat.data_ro.copy()

    p_d, a_d, b_d, c_d = build_random_IC(Nz, Nx, Lx,
                                        xP, zP, xK, zK,
                                        amp=ic_amp, seed=seed)

    p_f.dat.data[:]   = p_d
    Kxx_f.dat.data[:] = a_d
    Kxz_f.dat.data[:] = b_d
    Kzz_f.dat.data[:] = c_d

    project_psd(w, psd_floor, comm)
    w_old.assign(w)
    t, dt_val, step, next_save = 0.0, dt_init, 0, 0.0
    PETSc.Sys.Print("  ICs set.")

# ================================================================
#  SNES + PSD CALLBACK
# ================================================================
_psd_n = 0

def _snes_update(snes, step_):
    global _psd_n
    _psd_n += project_psd(w, psd_floor, comm)

problem = NonlinearVariationalProblem(F, w)
solver = NonlinearVariationalSolver(problem, solver_parameters={
    "snes_type": "newtonls", "snes_linesearch_type": "l2",
    "snes_rtol": 1e-8, "snes_atol": 1e-12, "snes_max_it": 25,
    "ksp_type": "preonly", "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
})
solver.snes.setUpdate(_snes_update)

# ================================================================
#  DIAGNOSTICS
# ================================================================
def get_diagnostics():
    _, af, bf, cf = w.subfunctions
    a, b, c = af.dat.data_ro, bf.dat.data_ro, cf.dat.data_ro
    ct  = 1.0 + c
    KK  = a**2 + 2*b**2 + ct**2
    pf  = w.subfunctions[0]
    maxK = comm.allreduce(float(np.sqrt(KK.max())) if KK.size > 0 else 0, op=MPI.MAX)
    maxp = comm.allreduce(float(np.abs(pf.dat.data_ro).max())
                          if pf.dat.data_ro.size > 0 else 0, op=MPI.MAX)
    return maxK, maxp


def compute_energy():
    pf, af, bf, cf = w.subfunctions
    g_loc = Gamma0 + grad(pf)
    K_tot = as_tensor([[af, bf], [bf, 1.0 + cf]])
    M_loc = K_tot + Constant(kappa)*Identity(2)
    KK_loc = af**2 + 2.0*bf**2 + (1.0 + cf)**2

    E_t = assemble(inner(dot(M_loc, g_loc), g_loc) * dx)
    E_m = assemble(Constant((1+epsilon)/gamma)
                   * ((KK_loc + Constant(epsilon))
                      / Constant(1+epsilon))**Constant(gamma/2) * dx)

    E_d  = assemble(Constant(eta/2) * (inner(grad(af),grad(af))
                    + 2*inner(grad(bf),grad(bf))
                    + inner(grad(cf),grad(cf))) * dx)
    E_d += assemble(Constant(eta/2)*Constant(sigma_ip)/h_F
                    * (jump(af)**2 + 2*jump(bf)**2 + jump(cf)**2) * dS)
    E_d += assemble(Constant(-eta)
                    * (inner(avg(grad(af)), jump(af, n_F))
                       + 2*inner(avg(grad(bf)), jump(bf, n_F))
                       + inner(avg(grad(cf)), jump(cf, n_F))) * dS)
    E_d += assemble(Constant(eta/2)*Constant(sigma_ip)/h_bdy
                    * (af**2 + cf**2) * ds)
    E_d -= assemble(Constant(eta)
                    * (dot(grad(af),n_F)*af + dot(grad(cf),n_F)*cf) * ds)
    return E_t, E_m, E_d

# ================================================================
#  OUTPUT  (with restart-safe truncation)
# ================================================================

# trim diagnostics.csv and fields.pvd past the checkpoint time
if resume and rank == 0:
    csv_path = f"{outdir}/diagnostics.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            lines = f.readlines()
        if len(lines) > 0:
            header, data = lines[0], lines[1:]
            kept = [row for row in data
                    if float(row.split(",")[1]) <= t + 1e-9]
            with open(csv_path, "w") as f:
                f.write(header)
                f.writelines(kept)
            PETSc.Sys.Print(f"  Trimmed diagnostics.csv: "
                            f"kept {len(kept)}/{len(data)} rows")

    pvd_path = f"{outdir}/fields.pvd"
    if os.path.exists(pvd_path):
        try:
            tree = ET.parse(pvd_path)
            coll = tree.getroot().find("Collection")
            if coll is not None:
                removed = 0
                for ds in list(coll):
                    if float(ds.attrib["timestep"]) > t + 1e-9:
                        f_rel = ds.attrib["file"]
                        full = f_rel if os.path.isabs(f_rel) \
                               else os.path.join(outdir, f_rel)
                        if os.path.exists(full):
                            os.remove(full)
                        coll.remove(ds)
                        removed += 1
                tree.write(pvd_path, xml_declaration=True, encoding="utf-8")
                PETSc.Sys.Print(f"  Trimmed fields.pvd: removed {removed} entries")
        except ET.ParseError as e:
            PETSc.Sys.Print(f"  Warning: could not parse {pvd_path} ({e})")
comm.Barrier()

pvd = VTKFile(f"{outdir}/fields.pvd", mode="a" if resume else "w")

p_out   = Function(V_p, name="pressure")
Kxx_out = Function(V_p, name="Kxx")
Kxz_out = Function(V_p, name="Kxz")
Kzz_out = Function(V_p, name="Kzz")
Kn_out  = Function(V_p, name="K_norm")
_Kn_dg  = Function(V_K)

def write_snapshot(t_now):
    pf, af, bf, cf = w.subfunctions
    p_out.assign(pf)
    Kxx_out.project(af); Kxz_out.project(bf); Kzz_out.project(cf)
    a, b, c = af.dat.data_ro, bf.dat.data_ro, cf.dat.data_ro
    ct = 1.0 + c
    _Kn_dg.dat.data[:] = np.sqrt(a**2 + 2*b**2 + ct**2)
    Kn_out.project(_Kn_dg)
    pvd.write(p_out, Kxx_out, Kxz_out, Kzz_out, Kn_out, time=t_now)


def write_checkpoint(t_now, dt_now, step_now, next_save_now):
    """Atomic write: .tmp then rename, so a crash mid-write can't corrupt."""
    tmp = f"{ckpt_path}.tmp"
    with CheckpointFile(tmp, "w") as cp:
        cp.save_mesh(mesh)
        cp.save_function(w)
        cp.set_attr("/", "t", float(t_now))
        cp.set_attr("/", "dt", float(dt_now))
        cp.set_attr("/", "step", int(step_now))
        cp.set_attr("/", "next_save", float(next_save_now))
    comm.Barrier()
    if rank == 0:
        os.replace(tmp, ckpt_path)
    comm.Barrier()


# diagnostics.csv: append if resuming (already trimmed), else write header
csv_f = csv_w = None
csv_fields = ["step","time","dt","max_K","max_p",
              "E_total","E_transport","E_metabolic","E_diffusion",
              "psd_newton","psd_post","wall_s"]
if rank == 0:
    csv_mode = "a" if resume else "w"
    csv_f = open(f"{outdir}/diagnostics.csv", csv_mode, newline="")
    csv_w = csv.DictWriter(csv_f, fieldnames=csv_fields)
    if not resume:
        csv_w.writeheader()

# ================================================================
#  TIME LOOP
# ================================================================
t0 = wallclock.time()
if not resume:
    write_snapshot(t)
    next_ckpt = checkpoint_every
else:
    # next checkpoint = first multiple of checkpoint_every strictly greater than t
    next_ckpt = (int(t // checkpoint_every) + 1) * checkpoint_every

hdr = f"{'step':>7s}  {'t':>9s}  {'dt':>8s}  {'||K||':>8s}  {'E_tot':>10s}  {'wall':>8s}"
PETSc.Sys.Print(hdr)
PETSc.Sys.Print("-" * len(hdr))

try:
    while t < T_final:
        dt_c.assign(dt_val)
        _psd_n = 0

        try:
            solver.solve(); ok = True
        except ConvergenceError:
            ok = False

        if not ok:
            w.assign(w_old)
            dt_val = max(dt_val * dt_shrink, dt_min)
            PETSc.Sys.Print(f"  ! solver failed, dt -> {dt_val:.2e}")
            if dt_val <= dt_min: break
            continue

        t += dt_val; step += 1
        n_post = project_psd(w, psd_floor, comm)
        dt_val = min(dt_val * dt_growth, dt_max)

        if step % diag_every == 0 or t >= next_save:
            maxK, maxp = get_diagnostics()
            Et, Em, Ed = compute_energy()
            E = Et + Em + Ed

            wall_s = wallclock.time() - t0
            wall   = (f"{int(wall_s//3600):02d}:"
                      f"{int(wall_s%3600//60):02d}:"
                      f"{int(wall_s%60):02d}")

            # SNES / PSD info — only announce if something looks off
            its = solver.snes.getIterationNumber()
            fn  = solver.snes.getFunctionNorm()
            alerts = []
            if its > 5:           alerts.append(f"SNES={its}")
            if fn > 1e-10:        alerts.append(f"fn={fn:.1e}")
            if _psd_n > 0:        alerts.append(f"psd_N={_psd_n}")
            if n_post > 0:        alerts.append(f"psd_P={n_post}")
            flag = ("  ! " + " ".join(alerts)) if alerts else ""

            PETSc.Sys.Print(
                f"{step:>7d}  {t:>9.3f}  {dt_val:>8.1e}  "
                f"{maxK:>8.3f}  {E:>10.3f}  {wall}{flag}")

            if csv_w:
                csv_w.writerow({
                    "step": step, "time": f"{t:.6f}", "dt": f"{dt_val:.6e}",
                    "max_K": f"{maxK:.6e}", "max_p": f"{maxp:.6e}",
                    "E_total": f"{E:.8e}", "E_transport": f"{Et:.8e}",
                    "E_metabolic": f"{Em:.8e}", "E_diffusion": f"{Ed:.8e}",
                    "psd_newton": _psd_n, "psd_post": n_post,
                    "wall_s": f"{wall_s:.1f}"})
                csv_f.flush()

        if t >= next_save:
            write_snapshot(t)
            next_save += save_every

        if t >= next_ckpt:
            write_checkpoint(t, dt_val, step, next_save)
            PETSc.Sys.Print(f"  * checkpoint @ t={t:.3f}")
            next_ckpt += checkpoint_every

        w_old.assign(w)

except Exception as e:
    PETSc.Sys.Print(f"\n*** {e}")
    raise
finally:
    write_snapshot(t)
    write_checkpoint(t, dt_val, step, next_save)
    if csv_f: csv_f.close()
    PETSc.Sys.Print(f"\nDone. t={t:.4f}, steps={step}, "
                    f"wall={wallclock.time()-t0:.1f}s")