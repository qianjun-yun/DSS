"""
M0-boost - powered boost-phase trajectory (ECI).

Prepends a powered-flight arc from the launch site (surface) to the burnout
state that the free-flight ellipse (trajectory.make_trajectory) starts from.

Model (simplified but physically representative): a parametric gravity-turn in
the engagement plane. We do NOT integrate full rocket EOM with mass flow; instead
we synthesize a smooth boost arc that:
  - starts at the launch site at rest (ground frame),
  - ends exactly at the burnout position with the burnout speed and flight-path
    angle from the minimum-energy free-flight solution (state continuity),
  - rises through a plausible altitude/speed profile over a boost duration
    T_boost in the survey range (180-300 s for ICBMs).

This gives a continuous launch->burnout->midcourse position/velocity time
history for the boost-phase plume signature to ride on. The boost arc shape is a
modeling convenience (FIDELITY: adequate for plume detection geometry, NOT a
thrust/structures model); documented as such.

All SI, ECI frame.
"""

import numpy as np
import trajectory as tj

R_E = tj.R_E
MU = tj.MU


def make_boost_segment(traj, T_boost=200.0, n_pts=120):
    """Synthesize a boost arc from launch site to the burnout state of `traj`.

    traj    : output of trajectory.make_trajectory (free-flight from burnout)
    T_boost : boost duration (s), survey range 180-300 s
    Returns dict with t, pos_eci, vel_eci, alt_km for the boost segment,
    time-shifted so that boost runs [-T_boost, 0] and burnout is at t=0
    (matching the free-flight clock).
    """
    # endpoints in ECI
    r_launch = traj["launch_ecef"]                 # surface, treated as ECI at epoch
    r_bo = traj["pos_eci"][0]                       # burnout position
    v_bo = traj["vel_eci"][0]                       # burnout velocity (vector)
    v_bo_mag = np.linalg.norm(v_bo)

    # build the engagement-plane basis (same plane the free-flight uses)
    e_r0 = r_launch / np.linalg.norm(r_launch)      # local vertical at launch
    # downrange direction: component of burnout position perpendicular to e_r0
    r_bo_hat = r_bo / np.linalg.norm(r_bo)
    downrange = r_bo_hat - np.dot(r_bo_hat, e_r0) * e_r0
    if np.linalg.norm(downrange) < 1e-9:
        downrange = np.array([1.0, 0, 0])
    e_dr = downrange / np.linalg.norm(downrange)

    # parametrize boost by normalized time s in [0,1]
    s = np.linspace(0, 1, n_pts)

    # altitude profile: smooth rise from 0 to burnout altitude (cubic ease-in)
    alt_bo = np.linalg.norm(r_bo) - R_E
    alt = alt_bo * (3 * s**2 - 2 * s**3)            # smoothstep 0->alt_bo

    # downrange distance profile: vehicle pitches over, so downrange grows
    # increasingly fast (quadratic-ish). Total downrange = arc from launch to
    # burnout ground projection.
    # ground-range central angle from launch to burnout subpoint:
    cos_ang = np.dot(e_r0, r_bo_hat)
    ground_ang = np.arccos(np.clip(cos_ang, -1, 1))   # rad
    downrange_dist = ground_ang * R_E * (s**2)        # accelerating downrange

    # position in plane: radial (vertical) + downrange (horizontal great-circle)
    # approximate as planar for the short boost arc
    pos = np.zeros((n_pts, 3))
    for i in range(n_pts):
        r_mag = R_E + alt[i]
        # rotate from local vertical toward downrange by the swept ground angle
        ang = downrange_dist[i] / R_E
        radial_dir = np.cos(ang) * e_r0 + np.sin(ang) * e_dr
        pos[i] = r_mag * radial_dir

    # speed profile: 0 at launch, v_bo_mag at burnout (smooth, ease-in)
    speed = v_bo_mag * (s**1.5)

    # velocity direction: blend from vertical (launch) to the burnout velocity
    v_bo_hat = v_bo / v_bo_mag
    vel = np.zeros((n_pts, 3))
    for i in range(n_pts):
        # blend direction: start along local vertical, end along v_bo
        e_r = pos[i] / np.linalg.norm(pos[i])
        w = s[i]
        dir_blend = (1 - w) * e_r + w * v_bo_hat
        dir_blend /= np.linalg.norm(dir_blend)
        vel[i] = speed[i] * dir_blend

    t = -T_boost * (1 - s)        # boost runs [-T_boost, 0], burnout at t=0
    return {
        "t": t, "pos_eci": pos, "vel_eci": vel,
        "alt_km": alt / 1e3, "T_boost": T_boost,
        "v_bo_mag": v_bo_mag,
    }


def make_full_trajectory(launch_latlon, target_latlon, T_boost=200.0,
                         n_boost=120, n_free=300, r_bo_alt=200e3):
    """Full launch->burnout->midcourse trajectory with a boost segment.

    Returns a dict combining boost + free-flight on a single clock where
    burnout is t=0, boost is negative time, midcourse is positive time.
    """
    traj = tj.make_trajectory(launch_latlon, target_latlon,
                              r_bo_alt=r_bo_alt, n_pts=n_free)
    boost = make_boost_segment(traj, T_boost=T_boost, n_pts=n_boost)

    # concatenate (boost excluding the duplicate burnout point, then free-flight)
    t_full = np.concatenate([boost["t"][:-1], traj["t"]])
    pos_full = np.vstack([boost["pos_eci"][:-1], traj["pos_eci"]])
    vel_full = np.vstack([boost["vel_eci"][:-1], traj["vel_eci"]])
    alt_full = (np.linalg.norm(pos_full, axis=1) - R_E) / 1e3
    # phase label: 'boost' for t<0, 'midcourse' for t>=0
    phase = np.where(t_full < 0, "boost", "midcourse")

    return {
        "t": t_full, "pos_eci": pos_full, "vel_eci": vel_full,
        "alt_km": alt_full, "phase": phase,
        "t_burnout": 0.0, "T_boost": T_boost,
        "boost": boost, "free": traj,
        "launch_ecef": traj["launch_ecef"], "target_ecef": traj["target_ecef"],
        "range_km": traj["range_km"], "sol": traj["sol"], "tof_s": traj["tof_s"],
    }


if __name__ == "__main__":
    full = make_full_trajectory((40, 100), (39, -77), T_boost=200.0)
    b = full["boost"]
    print("Boost-phase trajectory check\n")
    print(f"  boost duration       = {b['T_boost']:.0f} s")
    print(f"  burnout speed target = {b['v_bo_mag']/1e3:.2f} km/s")
    print(f"  boost start alt      = {b['alt_km'][0]:.1f} km (launch)")
    print(f"  boost end alt        = {b['alt_km'][-1]:.0f} km (burnout)")
    # continuity check at burnout
    pos_join_boost = b["pos_eci"][-1]
    pos_join_free = full["free"]["pos_eci"][0]
    vel_join_boost = b["vel_eci"][-1]
    vel_join_free = full["free"]["vel_eci"][0]
    dpos = np.linalg.norm(pos_join_boost - pos_join_free)
    dvel = np.linalg.norm(vel_join_boost - vel_join_free)
    print(f"\n  state continuity at burnout:")
    print(f"    position mismatch  = {dpos:.3e} m")
    print(f"    velocity mismatch  = {dvel:.3e} m/s")
    print(f"\n  full trajectory: {full['t'].size} samples, "
          f"t from {full['t'][0]:.0f}s (boost) to {full['t'][-1]:.0f}s (impact)")
    nb = np.sum(full["phase"] == "boost")
    print(f"  boost samples = {nb}, midcourse samples = {full['t'].size - nb}")
    # altitude monotonic in boost?
    print(f"  boost altitude monotonic rising: "
          f"{np.all(np.diff(b['alt_km']) >= -1e-6)}")
