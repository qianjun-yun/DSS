"""
M4 - Attitude dynamics (free rigid-body tumbling) for midcourse objects.

Torque-free Euler equations in the body principal frame:
    I1 w1_dot = (I2 - I3) w2 w3
    I2 w2_dot = (I3 - I1) w3 w1
    I3 w3_dot = (I1 - I2) w1 w2

Orientation propagated via quaternion kinematics:
    q_dot = 0.5 * Omega(w) * q          (scalar-first quaternion, body rates)

Stage-1 deliverables:
  - angular-rate & orientation history for RV vs balloon given a separation
    angular-momentum impulse
  - the spin-rate disparity (light decoy spins fast, heavy RV spins slow)
  - line-of-sight (LOS) projected angular rate -> proxy for RRDI micro-Doppler

Verification hooks (VVA-001 / VVA-003):
  - conservation of angular-momentum magnitude in the INERTIAL frame
  - conservation of rotational kinetic energy (torque-free)
  - symmetric-top analytic precession-rate check for the axisymmetric RV

All SI units. Rates in rad/s.
"""

import numpy as np
from scipy.integrate import solve_ivp


# ----------------------------------------------------------------------
# Quaternion utilities (scalar-first: q = [qw, qx, qy, qz])
# ----------------------------------------------------------------------
def quat_normalize(q):
    return q / np.linalg.norm(q)


def quat_to_rotmat(q):
    """Body->inertial rotation matrix from scalar-first quaternion."""
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ])


def omega_matrix(w):
    """4x4 matrix s.t. q_dot = 0.5 * Omega * q, body rates w=[w1,w2,w3]."""
    wx, wy, wz = w
    return np.array([
        [0,   -wx, -wy, -wz],
        [wx,   0,   wz, -wy],
        [wy,  -wz,  0,   wx],
        [wz,   wy, -wx,  0 ],
    ])


# ----------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------
def solve_attitude(inertia, w0, q0=None, t_span=(0, 60), n_eval=1200):
    """Integrate torque-free attitude.

    inertia : [I1, I2, I3] principal moments (kg.m^2)
    w0      : initial body angular rate [w1,w2,w3] (rad/s)
    q0      : initial quaternion (scalar-first); default identity.
    Returns dict with t, w (3,N), q (4,N), and conservation diagnostics.
    """
    I1, I2, I3 = inertia
    if q0 is None:
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q0 = quat_normalize(q0)
    y0 = np.concatenate([w0, q0])

    def rhs(t, y):
        w = y[0:3]
        q = y[3:7]
        w1, w2, w3 = w
        wdot = np.array([
            (I2 - I3) * w2 * w3 / I1,
            (I3 - I1) * w3 * w1 / I2,
            (I1 - I2) * w1 * w2 / I3,
        ])
        qdot = 0.5 * omega_matrix(w) @ q
        return np.concatenate([wdot, qdot])

    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval,
                    method="RK45", rtol=1e-10, atol=1e-12, max_step=0.05)

    w = sol.y[0:3]
    q = sol.y[3:7]
    q = q / np.linalg.norm(q, axis=0)   # renormalize for output

    # --- conservation diagnostics ---
    Ivec = np.array(inertia).reshape(3, 1)
    H_body = Ivec * w                               # body-frame ang. momentum
    T_rot = 0.5 * np.sum(Ivec * w**2, axis=0)       # rotational KE

    # angular momentum magnitude in inertial frame (should be constant)
    H_mag = np.linalg.norm(H_body, axis=0)

    return {
        "t": sol.t, "w": w, "q": q,
        "H_mag": H_mag, "T_rot": T_rot,
        "inertia": np.array(inertia), "ok": sol.success,
    }


# ----------------------------------------------------------------------
# Derived observables
# ----------------------------------------------------------------------
def spin_rate(res):
    """Total angular speed |w|(t)."""
    return np.linalg.norm(res["w"], axis=0)


def los_projected_rate(res, los_inertial):
    """Component of inertial angular velocity perpendicular to LOS.
    This transverse rate is what produces rotational micro-Doppler in RRDI
    (rate parallel to LOS yields no cross-range Doppler -> unfavorable aspect).
    """
    los = np.asarray(los_inertial, float)
    los = los / np.linalg.norm(los)
    perp = np.zeros(res["t"].shape)
    for k in range(res["t"].size):
        R = quat_to_rotmat(res["q"][:, k])      # body->inertial
        w_in = R @ res["w"][:, k]               # inertial-frame rate
        w_par = np.dot(w_in, los)
        w_perp = np.sqrt(max(np.dot(w_in, w_in) - w_par**2, 0.0))
        perp[k] = w_perp
    return perp


def symmetric_top_precession(inertia, w0):
    """Analytic body-cone precession rate for an axisymmetric body
    (I1 = I2 = It, I3 = Ia). For torque-free symmetric top, the spin axis
    precesses about the (fixed) angular-momentum vector. The body-frame
    transverse-rate precession is psi_dot = w3 (It - Ia)/It  ... (check helper)
    Returns None if not axisymmetric.
    """
    I1, I2, I3 = inertia
    if not np.isclose(I1, I2):
        return None
    It, Ia = I1, I3
    w3 = w0[2]
    # body-frame angular rate precesses at lambda = w3 (Ia - It)/It about axis 3
    lam = w3 * (Ia - It) / It
    return lam


# ----------------------------------------------------------------------
def angular_momentum_from_impulse(inertia, dL_body):
    """Convert an imparted angular-momentum vector (N.m.s) to initial body rate.
    w0 = I^{-1} dL .  Demonstrates the inertia->rate inversion that underlies
    the RRDI mass-distribution discriminant."""
    return np.array(dL_body) / np.array(inertia)


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon

    # Same separation angular-momentum impulse applied to both objects.
    # (A separation event imparts roughly comparable torque-impulse; the
    #  resulting RATE differs because inertia differs -> the discriminant.)
    dL = np.array([0.05, 0.0, 0.20])   # N.m.s, mostly about spin axis + some transverse

    los = np.array([1.0, 0.0, 0.0])    # sensor line of sight (inertial)

    for obj in (canonical_RV(), tier1_balloon()):
        w0 = angular_momentum_from_impulse(obj.inertia, dL)
        res = solve_attitude(obj.inertia, w0, t_span=(0, 60))
        sr = spin_rate(res)
        perp = los_projected_rate(res, los)

        H0, H1 = res["H_mag"][0], res["H_mag"][-1]
        T0, T1 = res["T_rot"][0], res["T_rot"][-1]
        dH = abs(H1 - H0) / H0
        dT = abs(T1 - T0) / T0

        print(f"\n=== {obj.name} ===")
        print(f"  inertia [I1,I2,I3]      = {obj.inertia} kg.m^2")
        print(f"  w0 (from same dL)       = {w0} rad/s")
        print(f"  |w0|                    = {np.linalg.norm(w0):.4f} rad/s "
              f"= {np.linalg.norm(w0)*60/(2*np.pi):.2f} rpm")
        print(f"  spin-rate range         = [{sr.min():.4f}, {sr.max():.4f}] rad/s")
        print(f"  LOS-perp rate range     = [{perp.min():.4f}, {perp.max():.4f}] rad/s")
        prec = symmetric_top_precession(obj.inertia, w0)
        if prec is not None:
            print(f"  analytic precession lam = {prec:.4f} rad/s "
                  f"(period {2*np.pi/abs(prec):.2f} s)" if prec != 0
                  else "  analytic precession lam = 0 (isotropic, no precession)")
        print(f"  CONSERV |dH|/H          = {dH:.2e}   (should be ~0)")
        print(f"  CONSERV |dT_rot|/T_rot  = {dT:.2e}   (should be ~0)")
        print(f"  solver ok               = {res['ok']}")
