"""
Adaptive time-step refinement (enhancement step 2).

Global 1-second stepping over a ~2000 s engagement is wasteful: most of the
flight has no detection (target occulted or out of range), and the expensive
quantities (focal-plane PSF, two-color, later RRDI attitude solves) only matter
when the sensor actually sees the target. This module builds a NON-UNIFORM time
grid: coarse spacing where nothing is detected, fine (down to 1 s) spacing inside
detection windows.

Approach:
  1. Pass 1 (cheap): on a coarse uniform grid, evaluate a detection predicate
     (target visible AND SNR over threshold) for the reference object (RV).
  2. Identify detection windows (contiguous coarse intervals where detection is
     true), padded by one coarse step on each side so the onset/cutoff is
     captured at fine resolution.
  3. Build the adaptive grid: coarse points everywhere, plus 1 s (configurable)
     points filling the windows. Deduplicate and sort.
  4. Object positions are obtained by interpolating a dense base trajectory; the
     satellite state is evaluated analytically at the adaptive times.

This keeps total sample count low while giving 1 s fidelity exactly where the
discrimination physics happens.

All SI, ECI frame.
"""

import numpy as np
import trajectory as tj
import satellite_orbit as so
import geometry_engine as ge
import passive_sensor as ps
import thermal_model as thm
import cluster as cl


def detection_predicate_grid(obj_pos_eci, pos_sat, eps, area, T_eq,
                             p_passive, snr_thresh=5.0):
    """Per-time detection flag for one object on a given grid (vectorized-ish)."""
    d = obj_pos_eci - pos_sat
    R = np.linalg.norm(d, axis=1)
    occ = ge.earth_occulted(pos_sat, obj_pos_eci)
    flags = np.zeros(R.size, dtype=bool)
    for k in range(R.size):
        if occ[k]:
            continue
        lb = ps.passive_link_budget(T_eq, eps, area, R[k], p=p_passive)
        snr = float(np.atleast_1d(lb["SNR"])[0])
        flags[k] = snr > snr_thresh
    return flags


def build_adaptive_grid(t_coarse, detect_flags, fine_dt=1.0, pad_steps=1):
    """Build a non-uniform time grid: coarse everywhere + fine_dt inside
    detection windows (padded by pad_steps coarse steps)."""
    n = t_coarse.size
    # expand detection windows by pad_steps
    refine = detect_flags.copy()
    idx = np.where(detect_flags)[0]
    for i in idx:
        lo = max(0, i - pad_steps); hi = min(n - 1, i + pad_steps)
        refine[lo:hi + 1] = True

    times = set(float(x) for x in t_coarse)   # keep all coarse points
    # add fine points inside each refined contiguous run
    in_run = False; run_start = 0
    runs = []
    for i in range(n):
        if refine[i] and not in_run:
            in_run = True; run_start = i
        elif not refine[i] and in_run:
            in_run = False; runs.append((run_start, i - 1))
    if in_run:
        runs.append((run_start, n - 1))
    for (a, b) in runs:
        t0, t1 = t_coarse[a], t_coarse[b]
        fine = np.arange(t0, t1 + fine_dt * 0.5, fine_dt)
        for x in fine:
            times.add(float(x))
    return np.array(sorted(times)), runs


def interp_positions(t_base, pos_base, t_query):
    """Linear-interpolate an (N,3) position history from base grid to query t."""
    out = np.zeros((t_query.size, 3))
    for k in range(3):
        out[:, k] = np.interp(t_query, t_base, pos_base[:, k])
    return out


def rrdi_detect_predicate_grid(obj_pos_eci, pos_sat, area, p_active,
                               snr_thresh=None):
    """Per-time RRDI-link detectability for one object (R^-4 link), WITHOUT the
    expensive attitude solve. Uses the coherent link budget only -> cheap window
    pre-scan. This defines where the (expensive) cueing chain is worth running."""
    import active_sensor as ac
    if p_active is None:
        p_active = ac.DEFAULT_ACTIVE
    if snr_thresh is None:
        snr_thresh = p_active.get("snr_threshold", 10.0)
    d = obj_pos_eci - pos_sat
    R = np.linalg.norm(d, axis=1)
    occ = ge.earth_occulted(pos_sat, obj_pos_eci)
    flags = np.zeros(R.size, dtype=bool)
    for k in range(R.size):
        if occ[k]:
            continue
        lb = ac.rrdi_link_budget(area, R[k], p=p_active)
        snr = float(np.atleast_1d(lb["SNR"])[0])
        flags[k] = snr > snr_thresh
    return flags


def make_adaptive_rrdi_windows(traj, sat, objs, p_active,
                               coarse_dt=20.0, fine_dt=1.0, base_pts=600,
                               snr_thresh=None):
    """Build an adaptive time grid for the RRDI driver: coarse everywhere, fine
    (fine_dt) only inside RRDI detection windows (where the R^-4 link closes for
    ANY object). Returns the adaptive times + the per-step 'in RRDI window' mask
    so the driver runs the expensive cueing chain ONLY on fine, in-window steps.
    """
    t_base = traj["t"]
    t_coarse = np.arange(t_base[0], t_base[-1] + coarse_dt * 0.5, coarse_dt)
    pos_sat_coarse, _ = sat.states(t_coarse)
    refine = np.zeros(t_coarse.size, dtype=bool)
    for o in objs:
        opos = interp_positions(t_base, o["pos_eci"], t_coarse)
        flags = rrdi_detect_predicate_grid(opos, pos_sat_coarse,
                                           o["obj"].area_proj_nominal,
                                           p_active, snr_thresh)
        refine |= flags
    t_adaptive, runs = build_adaptive_grid(t_coarse, refine, fine_dt=fine_dt,
                                           pad_steps=1)
    runs_t = [(t_coarse[a], t_coarse[b]) for a, b in runs]
    in_window = np.array([any(lo <= t <= hi for lo, hi in runs_t)
                          for t in t_adaptive])
    return {"t": t_adaptive, "in_window": in_window, "runs": runs,
            "t_coarse": t_coarse, "n_coarse": int(t_coarse.size),
            "n_adaptive": int(t_adaptive.size), "n_windows": len(runs),
            "coarse_dt": coarse_dt, "fine_dt": fine_dt}


def make_adaptive_engagement(launch_latlon=(40, 100), target_latlon=(39, -77),
                             sat_altitude=1000e3, sat_inclination=81.0,
                             band="LWIR", aperture=0.30,
                             coarse_dt=20.0, fine_dt=1.0, base_pts=600,
                             snr_thresh=5.0):
    """Produce an adaptive-time-grid engagement: dense base trajectory, coarse
    detection scan, fine refinement in detection windows. Returns everything the
    cluster driver needs evaluated on the adaptive grid."""
    # dense base trajectory for interpolation
    traj = tj.make_trajectory(launch_latlon, target_latlon, n_pts=base_pts)
    sat = so.place_for_overpass(traj, altitude=sat_altitude,
                                inclination_deg=sat_inclination)
    dep = cl.deploy_cluster(traj)
    objs = dep["objects"]

    t_base = traj["t"]
    # coarse grid
    t_coarse = np.arange(t_base[0], t_base[-1] + coarse_dt * 0.5, coarse_dt)
    pos_sat_coarse, _ = sat.states(t_coarse)

    p_passive = dict(ps.DEFAULT_PASSIVE); p_passive["band"] = band
    p_passive["D"] = aperture

    # detection predicate on the RV (reference); union with decoys for safety
    refine_flags = np.zeros(t_coarse.size, dtype=bool)
    for o in objs:
        obj_pos_coarse = interp_positions(t_base, o["pos_eci"], t_coarse)
        T_eq = thm.equilibrium_temperature(o["obj"].thermal_node())
        flags = detection_predicate_grid(obj_pos_coarse, pos_sat_coarse,
                                         o["obj"].eps, o["obj"].area_proj_nominal,
                                         T_eq, p_passive, snr_thresh)
        refine_flags |= flags

    t_adaptive, runs = build_adaptive_grid(t_coarse, refine_flags,
                                           fine_dt=fine_dt, pad_steps=1)

    # evaluate everything on the adaptive grid
    pos_sat, vel_sat = sat.states(t_adaptive)
    obj_pos_adaptive = [interp_positions(t_base, o["pos_eci"], t_adaptive)
                        for o in objs]

    return {
        "traj": traj, "sat": sat, "dep": dep, "objs": objs,
        "t": t_adaptive, "pos_sat": pos_sat, "vel_sat": vel_sat,
        "obj_pos": obj_pos_adaptive,
        "t_coarse": t_coarse, "refine_flags": refine_flags, "runs": runs,
        "coarse_dt": coarse_dt, "fine_dt": fine_dt,
        "n_coarse": int(t_coarse.size), "n_adaptive": int(t_adaptive.size),
        "n_fine_added": int(t_adaptive.size - np.sum(~refine_flags)),
    }


if __name__ == "__main__":
    eng = make_adaptive_engagement(coarse_dt=20.0, fine_dt=1.0)
    print("Adaptive time-step engagement\n")
    print(f"  base trajectory points : {eng['traj']['t'].size}")
    print(f"  coarse grid (dt={eng['coarse_dt']:.0f}s) : {eng['n_coarse']} points")
    print(f"  detection windows found : {len(eng['runs'])}")
    for (a, b) in eng["runs"]:
        print(f"     window: t={eng['t_coarse'][a]:.0f}..{eng['t_coarse'][b]:.0f} s "
              f"({(eng['t_coarse'][b]-eng['t_coarse'][a]):.0f}s wide)")
    print(f"  adaptive grid total     : {eng['n_adaptive']} points "
          f"(fine_dt={eng['fine_dt']:.0f}s in windows)")
    # compare to global-fine cost
    span = eng["t_coarse"][-1] - eng["t_coarse"][0]
    n_global_fine = int(span / eng["fine_dt"])
    print(f"  global 1s grid would be : {n_global_fine} points")
    print(f"  -> adaptive uses {eng['n_adaptive']/n_global_fine*100:.0f}% of the "
          f"global-1s sample count for the same in-window fidelity.")
    # verify fine spacing inside windows
    if eng["runs"]:
        a, b = eng["runs"][0]
        t0, t1 = eng["t_coarse"][a], eng["t_coarse"][b]
        mask = (eng["t"] >= t0) & (eng["t"] <= t1)
        dts = np.diff(eng["t"][mask])
        print(f"  in-window step sizes    : min {dts.min():.1f}s, max {dts.max():.1f}s "
              f"(should be ~{eng['fine_dt']:.0f}s)")
