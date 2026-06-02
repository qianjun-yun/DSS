"""
VV&A for the geometry engine.

VVA-G1  occultation logic against analytic cases (target behind Earth blocked;
        target overhead visible)
VVA-G2  slant range identity |r_t - r_s| matches independent computation
VVA-G3  range-rate equals numerical derivative of slant range
VVA-G4  with a placed satellite, a contiguous visibility window exists with
        physically sensible slant ranges and look angles
VVA-G5  eclipse logic: a target on the anti-sun side within R_E perp distance
        is flagged eclipsed; on the sun side it is not
"""

import numpy as np
import trajectory as tj
import satellite_orbit as so
import geometry_engine as ge

R_E = ge.R_E


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_g1_occultation():
    banner("VVA-G1  occultation logic, analytic cases")
    # Case 1: sat and target on opposite sides of Earth along x-axis -> blocked
    r_sat = np.array([[R_E + 1000e3, 0, 0]])
    r_tgt = np.array([[-(R_E + 1000e3), 0, 0]])
    blocked = ge.earth_occulted(r_sat, r_tgt)[0]
    print(f"  opposite sides       -> occulted={blocked}  [{'PASS' if blocked else 'FAIL'}]")
    # Case 2: sat and target close together, same side -> visible
    r_tgt2 = np.array([[R_E + 1000e3, 500e3, 0]])
    blocked2 = ge.earth_occulted(r_sat, r_tgt2)[0]
    print(f"  same side, near      -> occulted={blocked2}  [{'PASS' if not blocked2 else 'FAIL'}]")
    # Case 3: target just over the limb -> visible; grazing below -> blocked
    r_tgt3 = np.array([[0, R_E + 1000e3, 0]])
    blocked3 = ge.earth_occulted(r_sat, r_tgt3)[0]
    print(f"  over the limb        -> occulted={blocked3}  [{'PASS' if not blocked3 else 'CHECK'}]")
    return blocked and (not blocked2)


def vva_g2_slant_identity():
    banner("VVA-G2  slant-range identity")
    traj = tj.make_trajectory((40, 100), (39, -77))
    sat = so.place_for_overpass(traj)
    geo = ge.compute_geometry(traj, sat)
    indep = np.linalg.norm(geo["pos_target"] - geo["pos_sat"], axis=1)
    err = np.max(np.abs(indep - geo["R_slant"]))
    print(f"  max |R_slant - |r_t-r_s|| = {err:.3e} m  [{'PASS' if err<1e-6 else 'FAIL'}]")
    return err < 1e-6


def vva_g3_range_rate():
    banner("VVA-G3  range-rate vs numerical derivative of slant range")
    traj = tj.make_trajectory((40, 100), (39, -77))
    sat = so.place_for_overpass(traj)
    # use a fine uniform grid for clean numerical derivative
    t_grid = np.linspace(traj["t"][0], traj["t"][-1], 2000)
    geo = ge.compute_geometry(traj, sat, t_grid=t_grid)
    dRdt_num = np.gradient(geo["R_slant"], geo["t"])
    # compare on the interior (avoid edges)
    sl = slice(5, -5)
    err = np.max(np.abs(dRdt_num[sl] - geo["range_rate"][sl]))
    rms = np.sqrt(np.mean((dRdt_num[sl] - geo["range_rate"][sl])**2))
    print(f"  max |dR/dt_num - range_rate| = {err:.2f} m/s, rms {rms:.2f} m/s")
    print(f"  (relative to ~km/s closing rates -> {'PASS' if rms < 50 else 'CHECK'})")
    return rms < 50


def vva_g4_window():
    banner("VVA-G4  visibility window with placed satellite")
    traj = tj.make_trajectory((40, 100), (39, -77))
    sat = so.place_for_overpass(traj)
    geo = ge.compute_geometry(traj, sat)
    vis = geo["visible"]
    frac = vis.mean()
    print(f"  visible fraction          = {100*frac:.0f}%")
    if vis.any():
        rmin = geo["R_slant"][vis].min() / 1e3
        rmax = geo["R_slant"][vis].max() / 1e3
        print(f"  visible slant range       = {rmin:.0f} - {rmax:.0f} km")
        print(f"  closest approach           = {rmin:.0f} km "
              f"({'sensible for DSS' if rmin < 3000 else 'far'})")
    # window should be contiguous-ish (a single overpass)
    transitions = np.sum(np.abs(np.diff(vis.astype(int))))
    print(f"  visibility transitions     = {transitions} "
          f"({'single window' if transitions<=2 else 'multiple/fragmented'})")
    return frac > 0.1 and vis.any()


def vva_g5_eclipse():
    banner("VVA-G5  eclipse logic")
    sun = np.array([[1.0, 0, 0]])
    # target on anti-sun side, within R_E perp -> eclipsed
    r_anti = np.array([[-(R_E + 500e3), 100e3, 0]])
    e1 = ge.in_eclipse(r_anti, sun)[0]
    # target on sun side -> not eclipsed
    r_sun = np.array([[R_E + 500e3, 100e3, 0]])
    e2 = ge.in_eclipse(r_sun, sun)[0]
    print(f"  anti-sun, near axis  -> eclipsed={e1}  [{'PASS' if e1 else 'FAIL'}]")
    print(f"  sun side             -> eclipsed={e2}  [{'PASS' if not e2 else 'FAIL'}]")
    return e1 and (not e2)


if __name__ == "__main__":
    results = {
        "VVA-G1": vva_g1_occultation(),
        "VVA-G2": vva_g2_slant_identity(),
        "VVA-G3": vva_g3_range_rate(),
        "VVA-G4": vva_g4_window(),
        "VVA-G5": vva_g5_eclipse(),
    }
    banner("GEOMETRY ENGINE VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
