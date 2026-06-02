"""
Cluster deployment (Stage-4 thickening step 1).

At boost-end the unitary target separates into a CLUSTER: one RV plus several
decoys. Each object receives a small delta-V increment (M2 release dynamics) so
the cluster disperses along the midcourse trajectory. This module:

  - takes the base trajectory (M0) as the cluster centroid path
  - assigns each object a separation delta-V (drawn from release statistics)
  - propagates each object's relative offset: dr(t) = dV * (t - t_deploy)
    (first-order free-midcourse dispersion, per the survey: relative
     displacement grows ~linearly under common gravity)
  - returns per-object ECI position time histories

This lets the focal-plane layer render the cluster as MULTIPLE PSFs whose
angular separations grow with time and shrink with slant range -- exercising the
resolve/blend (data-association) physics the PSF layer already validated.

Scope: positions/geometry of the cluster. Per-object radiometric + tumbling
discrimination reuses Stage-3 objects; full RRDI cueing is the next step.

All SI, ECI frame.
"""

import numpy as np
from objects import canonical_RV, tier1_balloon
from objects_ext import (tier2_shaped_balloon, tier3_thermal_replica,
                         tier4_active_managed)
import release_dynamics as rel


def default_cluster():
    """A representative threat cluster: 1 RV + 4 decoys (one per tier)."""
    return [
        canonical_RV(),
        tier1_balloon(),
        tier2_shaped_balloon(),
        tier3_thermal_replica(),
        tier4_active_managed(),
    ]


def assign_separation_dv(cluster, impulse=5.0, tipoff_sigma=0.02,
                         dv_scale=2.0, seed=3):
    """Assign each object a separation delta-V vector (m/s).

    The separation mechanism imparts a roughly common impulse; the resulting
    delta-V magnitude differs by mass (dV = impulse / m), and the direction has
    a random tip-off spread. Lighter decoys get larger dV (disperse faster) --
    the kinematic complement of the D5 tumbling discriminant.
    """
    rng = np.random.default_rng(seed)
    dvs = []
    for obj in cluster:
        # linear dV from common impulse: lighter -> faster separation
        dv_mag = dv_scale * impulse / obj.mass
        # random direction in a cone roughly transverse to flight
        theta = rng.normal(0, 0.3)            # small polar spread
        phi = rng.uniform(0, 2*np.pi)
        direction = np.array([np.sin(theta)*np.cos(phi),
                              np.sin(theta)*np.sin(phi),
                              np.cos(theta)])
        dvs.append(dv_mag * direction)
    # RV gets near-zero separation dV (it IS the reference; bus releases it gently)
    dvs[0] = dvs[0] * 0.1
    return dvs


def deploy_cluster(traj, cluster=None, t_deploy_frac=0.02, **kw):
    """Build per-object ECI trajectories for the cluster.

    traj          : base trajectory (M0), used as cluster centroid
    t_deploy_frac : fraction of flight at which deployment occurs (post-boost)
    Returns dict: per-object pos_eci arrays on traj['t'], plus dv assignments.
    """
    if cluster is None:
        cluster = default_cluster()
    t = traj["t"]
    t_deploy = t_deploy_frac * t[-1]
    dvs = assign_separation_dv(cluster, **kw)

    # build a local frame at deployment to express the dispersion offsets.
    # Use the velocity direction and two transverse axes.
    base_pos = traj["pos_eci"]
    base_vel = traj["vel_eci"]
    # velocity unit at deploy
    i_dep = np.searchsorted(t, t_deploy)
    vhat = base_vel[i_dep] / np.linalg.norm(base_vel[i_dep])
    # transverse basis
    tmp = np.array([0, 0, 1.0])
    e_a = np.cross(vhat, tmp); e_a /= np.linalg.norm(e_a)
    e_b = np.cross(vhat, e_a)
    basis = np.stack([vhat, e_a, e_b])      # rows: along, transverse-a, transverse-b

    objects_eci = []
    for obj, dv in zip(cluster, dvs):
        # express dv (given in a generic local frame) in ECI via basis
        dv_eci = dv[0]*basis[0] + dv[1]*basis[1] + dv[2]*basis[2]
        pos = base_pos.copy()
        dt = np.clip(t - t_deploy, 0, None)          # zero before deployment
        pos = base_pos + np.outer(dt, dv_eci)        # linear dispersion
        objects_eci.append({
            "name": obj.name, "obj": obj,
            "pos_eci": pos, "dv_eci": dv_eci,
            "dv_mag": float(np.linalg.norm(dv_eci)),
        })
    return {"t": t, "t_deploy": t_deploy, "objects": objects_eci,
            "centroid_pos": base_pos}


if __name__ == "__main__":
    import trajectory as tj
    traj = tj.make_trajectory((40, 100), (39, -77))
    dep = deploy_cluster(traj)
    print(f"Cluster deployment at t = {dep['t_deploy']:.0f} s\n")
    print(f"{'object':28s} {'dV (m/s)':>9s}  separation at end of flight")
    base = dep["centroid_pos"]
    for o in dep["objects"]:
        # separation from RV (object 0) at final time
        sep_from_rv = np.linalg.norm(o["pos_eci"][-1] - dep["objects"][0]["pos_eci"][-1])
        print(f"{o['name']:28s} {o['dv_mag']:9.3f}  {sep_from_rv/1e3:8.1f} km")
    # cluster angular extent vs time (from a nominal 1000 km range)
    print("\nCluster physical spread (max pairwise separation) over flight:")
    P = np.stack([o["pos_eci"] for o in dep["objects"]])  # (nobj, nt, 3)
    for frac in [0.1, 0.3, 0.6, 1.0]:
        k = int(frac*(traj["t"].size-1))
        pts = P[:, k, :]
        maxsep = 0
        for i in range(len(pts)):
            for j in range(i+1, len(pts)):
                maxsep = max(maxsep, np.linalg.norm(pts[i]-pts[j]))
        print(f"  t={traj['t'][k]:5.0f}s ({frac*100:3.0f}%): max spread {maxsep/1e3:6.2f} km")
