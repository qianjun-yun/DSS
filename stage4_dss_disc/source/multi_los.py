"""
Multi-LOS stereo RRDI inertia-asymmetry reconstruction.

The single-LOS envelope discriminant cannot separate a slender tri-axial RV from
a slender axisymmetric replica (both show large omega_perp modulation from
projection geometry). The distinguishing invariant is the FULL angular-velocity
magnitude |omega(t)|:
  - axisymmetric torque-free body: |omega| is CONSTANT (body cone rolls steadily
    on the space cone),
  - tri-axial body: |omega| OSCILLATES (Jacobi-elliptic polhode).
A single LOS measures only |omega_perp,i| = |omega x n_i| (projection-modulated
for BOTH cases). Multiple simultaneous LOS recover omega(t) and hence |omega|,
whose modulation flags tri-axiality.

Reconstruction (linear in M = omega omega^T, symmetric, via tr(M) and the
quadratic form):
  m_i^2 = |omega x n_i|^2 = |omega|^2 - (omega . n_i)^2 = tr(M) - n_i^T M n_i
For an ORTHONORMAL LOS triad this collapses to the closed form
  |omega|^2 = (1/2) sum_i m_i^2.
For general LOS, a ridge least-squares solves the 6 entries of M; the quality is
governed by LOS ANGULAR DIVERSITY (a constellation-geometry constraint).

Key practical point: the tri-axial |omega| modulation is only a few percent, so
white per-LOS measurement noise must be suppressed. A low-pass (moving-average)
filter rejects the white noise while preserving the slow polhode oscillation,
recovering the separation.

All SI. Reuses attitude_dynamics.
"""

import numpy as np
import attitude_dynamics as att


def omega_true_history(inertia, w0, n_periods=5, n_eval=400):
    """True angular velocity history in the inertial frame and its times."""
    wm = np.linalg.norm(w0)
    Tp = 2 * np.pi / wm if wm > 0 else 1.0
    ar = att.solve_attitude(np.asarray(inertia), w0,
                            t_span=(0, n_periods * Tp), n_eval=n_eval)
    w_in = np.zeros((3, ar["w"].shape[1]))
    for k in range(ar["w"].shape[1]):
        w_in[:, k] = att.quat_to_rotmat(ar["q"][:, k]) @ ar["w"][:, k]
    return ar["t"], w_in


def los_measurements(w_in, los_dirs, noise_frac=0.03, rng=None):
    """Per-LOS transverse-rate measurement m_i(t) = |omega x n_i| with noise."""
    if rng is None:
        rng = np.random.default_rng(0)
    K = len(los_dirs); N = w_in.shape[1]
    M = np.zeros((K, N))
    for i, n in enumerate(los_dirs):
        n = np.asarray(n, float) / np.linalg.norm(n)
        cross = np.cross(w_in.T, n).T
        m = np.linalg.norm(cross, axis=0)
        M[i] = m * (1 + noise_frac * rng.standard_normal(N))
    return np.clip(M, 0, None)


def _design_row(n):
    nx, ny, nz = n
    return np.array([1 - nx*nx, 1 - ny*ny, 1 - nz*nz,
                     -2*nx*ny, -2*nx*nz, -2*ny*nz])


def los_diversity(los_dirs):
    """LOS angular diversity = conditioning of the reconstruction design matrix
    (min/max singular value ratio of the K x 6 design matrix; higher = better)."""
    A = np.array([_design_row(np.asarray(n, float)/np.linalg.norm(n))
                  for n in los_dirs])
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[-1] / s[0]) if s[0] > 0 else 0.0


def reconstruct_omega_mag(M_meas, los_dirs, ridge=1e-6):
    """Reconstruct |omega(t)| from multi-LOS measurements.
    Orthonormal triad -> closed form; otherwise ridge least-squares for M."""
    los = [np.asarray(n, float) / np.linalg.norm(n) for n in los_dirs]
    A = np.array([_design_row(n) for n in los])
    AtA = A.T @ A + ridge * np.eye(6)
    Ainv = np.linalg.solve(AtA, A.T)
    N = M_meas.shape[1]
    wmag = np.zeros(N)
    for k in range(N):
        m6 = Ainv @ (M_meas[:, k] ** 2)
        trM = m6[0] + m6[1] + m6[2]
        wmag[k] = np.sqrt(max(trM, 0.0))
    return wmag


def smooth(x, frac=0.05):
    """Moving-average low-pass to reject white measurement noise. Window is a
    fraction of the series length (captures the slow polhode oscillation)."""
    w = max(3, int(len(x) * frac) | 1)      # odd window
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid")


def omega_mag_modulation(wmag, do_smooth=True):
    h = smooth(wmag) if do_smooth else wmag
    if h.max() + h.min() <= 0:
        return 0.0
    return float((h.max() - h.min()) / (h.max() + h.min()))


def make_los_set(n_sat, spread_deg, base=None, seed=0):
    """n_sat LOS directions within a cone of half-angle ~spread_deg about base
    (models satellites viewing the target from a limited angular sector)."""
    if base is None:
        base = np.array([1.0, 0, 0])
    base = np.asarray(base, float) / np.linalg.norm(base)
    rng = np.random.default_rng(seed)
    tmp = np.array([0, 0, 1.0]) if abs(base[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(base, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(base, e1)
    sp = np.radians(min(spread_deg, 80.0))
    dirs = []
    for _ in range(n_sat):
        a = sp * rng.standard_normal() * 0.6
        b = sp * rng.standard_normal() * 0.6
        d = np.cos(a) * np.cos(b) * base + np.sin(a) * e1 + np.cos(a) * np.sin(b) * e2
        dirs.append(d / np.linalg.norm(d))
    return dirs


def orthonormal_triad():
    return [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]


if __name__ == "__main__":
    import inertia_asymmetry as ia

    rv = ia.realistic_rv_inertia(0.05)             # slender tri-axial RV
    rep = ia.triaxial_inertia(0.70, 0.70, 0.16)    # slender axisymmetric replica
    w0 = np.array([0.05, 0.04, 0.03])

    _, w_rv = omega_true_history(rv, w0)
    _, w_rep = omega_true_history(rep, w0)
    true_rv = omega_mag_modulation(np.linalg.norm(w_rv, axis=0), do_smooth=False)
    true_rep = omega_mag_modulation(np.linalg.norm(w_rep, axis=0), do_smooth=False)
    print("Multi-LOS stereo RRDI: separating slender tri-axial RV from")
    print("slender axisymmetric replica via reconstructed |omega| modulation\n")
    print(f"  TRUE |omega| modulation: RV {true_rv*100:.2f}%, replica {true_rep*100:.2f}%\n")

    # 1) ideal orthonormal triad at several noise levels (with smoothing)
    print("1) Ideal orthonormal LOS triad (wide angular diversity):")
    print(f"   {'noise':>6s} {'RV recon':>9s} {'rep recon':>10s} {'sep?':>5s}")
    triad = orthonormal_triad()
    for noise in [0.05, 0.03, 0.01]:
        rng = np.random.default_rng(2)
        rv_m = omega_mag_modulation(reconstruct_omega_mag(
            los_measurements(w_rv, triad, noise, rng), triad))
        rep_m = omega_mag_modulation(reconstruct_omega_mag(
            los_measurements(w_rep, triad, noise, rng), triad))
        sep = "Y" if (rv_m - rep_m) > 0.015 else "n"
        print(f"   {noise*100:5.0f}% {rv_m*100:8.2f}% {rep_m*100:9.2f}% {sep:>5s}")

    # 2) reconstruction reliability vs LOS angular diversity
    print("\n2) Reconstruction reliability vs LOS angular diversity (3% noise):")
    print("   (diversity = min/max singular value of the 6-param design matrix;")
    print("    below ~0.02 the |omega| solve is ill-conditioned and UNRELIABLE)")
    DIV_FLOOR = 0.02
    print(f"   {'config':24s} {'diversity':>10s} {'reliable?':>10s}")
    geoms = [("orthonormal triad", orthonormal_triad()),
             ("6 sat, 70deg sector", make_los_set(6, 70, seed=1)),
             ("6 sat, 40deg sector", make_los_set(6, 40, seed=1)),
             ("6 sat, 15deg sector", make_los_set(6, 15, seed=1))]
    for label, los in geoms:
        div = los_diversity(los)
        reliable = "YES" if div >= DIV_FLOOR else "no (ill-cond)"
        print(f"   {label:24s} {div:10.3f} {reliable:>10s}")
    print("\n  Only wide-angular-diversity geometry (approaching an orthonormal")
    print("  triad) yields a well-conditioned |omega| reconstruction. A realistic")
    print("  single-shell LEO constellation views a midcourse target from a narrow")
    print("  angular sector (all satellites 'below' it) -> clustered LOS -> the")
    print("  6-D reconstruction is ill-conditioned and the few-percent tri-axial")
    print("  |omega| signal cannot be reliably recovered. HONEST CONCLUSION: stereo")
    print("  RRDI separates slender-vs-slender ONLY with wide cross-plane angular")
    print("  separation between illuminating satellites -- a stressing geometry")
    print("  requirement, not a free benefit of any multi-satellite look.")
