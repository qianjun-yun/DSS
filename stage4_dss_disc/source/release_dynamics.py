"""
M2 - Release / separation dynamics.

Maps a separation event to:
  (1) the angular-momentum impulse dL imparted to each object, and
  (2) the relative trajectory dispersion over midcourse.

Key physics for the discrimination problem:
  A separation mechanism (spring / gas / tensioned lanyard) imparts a roughly
  fixed LINEAR impulse p with some random offset/tip-off. The angular-momentum
  impulse is dL = r_offset x p, where r_offset is the moment arm from the
  object CoM to the line of action of p.

  Because the separation HARDWARE is similar for all objects, the impulse
  magnitude |p| and tip-off statistics are similar across the cloud. The
  resulting tumbling RATE, however, is omega = dL / I -- so a light decoy
  (low I) tumbles much faster than a heavy RV under the SAME separation
  statistics. This is the physical basis of the D5 tumbling discriminant:
  it is a POPULATION-LEVEL signature, robust to the adversary's choices unless
  they precisely null tip-off for every object (hard, and a non-tumbling
  object is itself anomalous).

This module provides:
  - dL_from_separation: deterministic dL given impulse + moment arm
  - sample_dL_population: Monte-Carlo dL over plausible tip-off statistics
  - trajectory_dispersion: relative drift from a delta-V increment

All SI units.
"""

import numpy as np


def dL_from_separation(impulse_mag, moment_arm_vec, direction=None):
    """Angular-momentum impulse dL = r x p.
    impulse_mag    : |p| (N.s)
    moment_arm_vec : r_offset (m), vector from CoM to line of action
    direction      : unit vector of p (default +z body axis = separation push)
    """
    if direction is None:
        direction = np.array([0.0, 0.0, 1.0])
    p = impulse_mag * (direction / np.linalg.norm(direction))
    return np.cross(moment_arm_vec, p)


def sample_dL_population(n, impulse_mag, tipoff_arm_sigma, rng=None):
    """Monte-Carlo sample of dL vectors for a population of separations.

    impulse_mag       : nominal separation impulse |p| (N.s), along +z
    tipoff_arm_sigma  : std of the lateral moment arm (m) -- the tip-off offset
                        of the impulse line of action from the CoM.
    Returns array (n,3) of dL vectors.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    # lateral offsets in x,y produce torque about transverse axes
    rx = rng.normal(0.0, tipoff_arm_sigma, n)
    ry = rng.normal(0.0, tipoff_arm_sigma, n)
    rz = np.zeros(n)                     # axial offset doesn't torque an axial push
    r = np.stack([rx, ry, rz], axis=1)
    p = np.array([0.0, 0.0, impulse_mag])
    dL = np.cross(r, p)                  # (n,3)
    return dL


def omega0_population(dL_samples, inertia):
    """Convert dL samples to initial body rates w0 = I^{-1} dL, return |w0|."""
    Ivec = np.array(inertia)
    w0 = dL_samples / Ivec               # broadcast (n,3)/(3,)
    return np.linalg.norm(w0, axis=1), w0


def trajectory_dispersion(delta_v_vec, t_array):
    """Relative position drift from a separation delta-V increment.
    In free midcourse (no thrust, common gravity to first order), relative
    displacement grows linearly: dr(t) = delta_v * t.
    Returns (N,3) relative position vs t (m).
    """
    dv = np.asarray(delta_v_vec, float).reshape(1, 3)
    t = np.asarray(t_array, float).reshape(-1, 1)
    return dv * t


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon
    from objects_ext import (tier2_shaped_balloon, tier3_thermal_replica,
                             tier4_active_managed)

    # Same separation statistics for all objects.
    impulse = 5.0          # N.s nominal separation impulse
    tipoff_sigma = 0.02    # 2 cm tip-off arm std
    rng = np.random.default_rng(42)

    print("Population tumbling-rate statistics under IDENTICAL separation hardware")
    print(f"(impulse={impulse} N.s, tip-off arm sigma={tipoff_sigma*100:.0f} cm)\n")
    print(f"{'object':28s} {'mean |w0|':>10s} {'std |w0|':>9s}  {'rpm':>6s}")
    objs = [canonical_RV(), tier1_balloon(), tier2_shaped_balloon(),
            tier3_thermal_replica(), tier4_active_managed()]
    for obj in objs:
        dL = sample_dL_population(2000, impulse, tipoff_sigma, rng=np.random.default_rng(42))
        wmag, _ = omega0_population(dL, obj.inertia)
        print(f"{obj.name:28s} {wmag.mean():10.4f} {wmag.std():9.4f}  "
              f"{wmag.mean()*60/(2*np.pi):6.2f}")

    print("\nThe RV's high inertia keeps its tumbling rate LOW and TIGHT;")
    print("light decoys show systematically higher, broader tumbling-rate")
    print("distributions under the same separation statistics (D5 population signature).")
