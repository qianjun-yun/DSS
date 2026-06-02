"""
M8 <-> stereo-RRDI connector (stereo coverage analysis).

Direction 4 (multi_los) established that separating a slender tri-axial RV from
a slender axisymmetric replica needs simultaneous lines of sight with WIDE
cross-plane angular diversity. This module evaluates, for a given Walker
constellation and engagement, whether the constellation actually GENERATES that
geometry: at each time it collects the LOS from every satellite that
simultaneously sees the target, computes the inter-LOS angular spread and the
reconstruction-conditioning (the multi_los diversity metric), and reports the
fraction of the engagement during which stereo inertia reconstruction is
feasible.

This turns the abstract "stressing geometry requirement" into a concrete,
quantified constellation-design constraint: a constellation may give 100% passive
custody and yet near-0% stereo-discrimination-capable geometry.

All SI, ECI frame. Reuses constellation (M8) + multi_los (direction 4).
"""

import numpy as np
import constellation as cn
import multi_los as ml
import geometry_engine as ge

R_E = cn.R_E


def _los_dirs_to_target(pos_sats, pos_tgt, visible_idx):
    """Unit LOS vectors from each visible satellite to the target."""
    dirs = []
    for i in visible_idx:
        d = pos_tgt - pos_sats[i]
        n = np.linalg.norm(d)
        if n > 0:
            dirs.append(d / n)
    return dirs


def max_pairwise_angle_deg(los_dirs):
    """Largest angle between any pair of LOS directions (deg) -- a simple
    measure of angular baseline spread."""
    if len(los_dirs) < 2:
        return 0.0
    best = 0.0
    for i in range(len(los_dirs)):
        for j in range(i + 1, len(los_dirs)):
            c = np.clip(np.dot(los_dirs[i], los_dirs[j]), -1, 1)
            best = max(best, np.degrees(np.arccos(c)))
    return best


def stereo_coverage(constellation, traj, t_grid=None,
                    max_range_km=2000.0, div_floor=0.02, min_sats=3):
    """Per-time stereo-reconstruction feasibility over an engagement.

    For each time step within RRDI range: collect simultaneously-visible
    satellites' LOS, compute the inter-LOS angular spread and the multi_los
    reconstruction-conditioning (diversity). Stereo is 'feasible' when
    >= min_sats are in range AND the diversity exceeds div_floor.

    Returns per-step arrays + summary.
    """
    if t_grid is None:
        t_grid = traj["t"]
    tt = traj["t"]
    pos_t = np.zeros((t_grid.size, 3))
    for k in range(3):
        pos_t[:, k] = np.interp(t_grid, tt, traj["pos_eci"][:, k])
    pos_s, _ = constellation.states(t_grid)            # (n_sat, n_t, 3)
    n_sat = pos_s.shape[0]

    n_inrange = np.zeros(t_grid.size, dtype=int)
    max_angle = np.zeros(t_grid.size)
    diversity = np.zeros(t_grid.size)
    feasible = np.zeros(t_grid.size, dtype=bool)

    for k in range(t_grid.size):
        vis_idx = []
        for i in range(n_sat):
            d = pos_t[k] - pos_s[i, k]
            R = np.linalg.norm(d)
            if R / 1e3 > max_range_km:
                continue
            if ge.earth_occulted(pos_s[i, k][None, :], pos_t[k][None, :])[0]:
                continue
            vis_idx.append(i)
        n_inrange[k] = len(vis_idx)
        if len(vis_idx) >= 2:
            dirs = _los_dirs_to_target(pos_s[:, k, :], pos_t[k], vis_idx)
            max_angle[k] = max_pairwise_angle_deg(dirs)
            if len(vis_idx) >= min_sats:
                diversity[k] = ml.los_diversity(dirs)
        feasible[k] = (n_inrange[k] >= min_sats) and (diversity[k] >= div_floor)

    return {
        "t": t_grid, "n_inrange": n_inrange, "max_angle_deg": max_angle,
        "diversity": diversity, "feasible": feasible,
        "stereo_feasible_fraction": float(feasible.mean()),
        "mean_max_angle_deg": float(max_angle[n_inrange >= 2].mean())
        if np.any(n_inrange >= 2) else 0.0,
        "max_diversity": float(diversity.max()),
        "rrdi_inrange_fraction": float((n_inrange >= 1).mean()),
    }


if __name__ == "__main__":
    import trajectory as tj

    traj = tj.make_trajectory((40, 100), (39, -77))
    print("M8 <-> stereo-RRDI connector: does the constellation generate the")
    print("wide-baseline geometry stereo inertia reconstruction requires?\n")

    print(f"  {'constellation':22s} {'RRDI cov':>9s} {'stereo feas':>12s} "
          f"{'mean LOS spread':>16s} {'max div':>8s}")
    configs = [
        ("Delta 81:24/4/1", 24, 4, 1, 1000e3),
        ("Delta 81:48/6/1", 48, 6, 1, 1000e3),
        ("Delta 81:66/6/1", 66, 6, 1, 1000e3),
        ("Delta 70:48/8/1", 48, 8, 1, 800e3),
    ]
    for label, t, p, f, alt in configs:
        inc = float(label.split(":")[0].split()[-1])
        con = cn.WalkerConstellation(altitude=alt, inclination_deg=inc,
                                     t=t, p=p, f=f, kind="delta")
        sc = stereo_coverage(con, traj, max_range_km=2000.0)
        print(f"  {label:22s} {sc['rrdi_inrange_fraction']*100:8.0f}% "
              f"{sc['stereo_feasible_fraction']*100:11.0f}% "
              f"{sc['mean_max_angle_deg']:14.1f}deg "
              f"{sc['max_diversity']:8.3f}")
    print("\n  RRDI coverage (>=1 sat in range) is high, but stereo-feasible")
    print("  geometry (>=3 sats with adequate angular diversity) is far rarer:")
    print("  this quantifies the gap between passive/active custody and the")
    print("  wide-baseline stereo geometry needed to separate slender-vs-slender.")
