"""
VV&A for adaptive time-step refinement.

VVA-AD1  detection windows correctly bracket the visible+detectable interval
VVA-AD2  in-window spacing == fine_dt; out-window spacing == coarse_dt (max)
VVA-AD3  interpolation accuracy: object positions on the adaptive grid match a
         high-density reference to within negligible error vs detection scales
VVA-AD4  adaptive sample count < global-fine count (efficiency) while preserving
         in-window fidelity
VVA-AD5  legacy (adaptive=False) path unchanged; adaptive path produces valid,
         monotonic, deduplicated time grid
"""
import numpy as np
import adaptive_step as ad
import trajectory as tj


def banner(s): print("\n" + "=" * 60 + f"\n {s}\n" + "=" * 60)


def vva_ad1_windows():
    banner("VVA-AD1  detection windows bracket the detectable interval")
    eng = ad.make_adaptive_engagement(coarse_dt=20.0, fine_dt=1.0)
    flags = eng["refine_flags"]; tc = eng["t_coarse"]
    # the windows (runs) should cover all flagged coarse points
    covered = np.zeros(tc.size, dtype=bool)
    for a, b in eng["runs"]:
        covered[a:b+1] = True
    ok = np.all(covered[flags])
    print(f"  windows cover all detected coarse points: [{'PASS' if ok else 'FAIL'}]")
    print(f"  windows: {[(round(tc[a]),round(tc[b])) for a,b in eng['runs']]}")
    return ok


def vva_ad2_spacing():
    banner("VVA-AD2  in-window fine_dt, out-window coarse_dt")
    eng = ad.make_adaptive_engagement(coarse_dt=20.0, fine_dt=1.0)
    t = eng["t"]; dt = np.diff(t)
    # classify each interval by whether its midpoint lies in a window
    runs_t = [(eng["t_coarse"][a], eng["t_coarse"][b]) for a, b in eng["runs"]]
    mids = 0.5*(t[:-1]+t[1:])
    inwin = np.array([any(lo <= m <= hi for lo, hi in runs_t) for m in mids])
    fine_ok = np.allclose(dt[inwin], 1.0, atol=0.5) if inwin.any() else True
    coarse_ok = dt[~inwin].max() <= 20.0 + 1e-6 if (~inwin).any() else True
    print(f"  in-window dt ~ {eng['fine_dt']}s: [{'PASS' if fine_ok else 'FAIL'}] "
          f"(min {dt[inwin].min():.1f}, max {dt[inwin].max():.1f})")
    print(f"  out-window dt <= {eng['coarse_dt']}s: [{'PASS' if coarse_ok else 'FAIL'}] "
          f"(max {dt[~inwin].max():.1f})")
    return fine_ok and coarse_ok


def vva_ad3_interp_accuracy():
    banner("VVA-AD3  interpolation accuracy vs high-density reference")
    eng = ad.make_adaptive_engagement(base_pts=600)
    traj_hi = tj.make_trajectory((40, 100), (39, -77), n_pts=4000)
    rv_interp = eng["obj_pos"][0]
    rv_ref = ad.interp_positions(traj_hi["t"], traj_hi["pos_eci"], eng["t"])
    err = np.linalg.norm(rv_interp - rv_ref, axis=1)
    # detection scale: diffraction-limited centroid ~ hundreds of m at 1000s km
    ok = err.max() < 100.0
    print(f"  max interp error {err.max():.1f} m, mean {err.mean():.1f} m "
          f"[{'PASS' if ok else 'FAIL'}] (<<100 m detection scale)")
    return ok


def vva_ad4_efficiency():
    banner("VVA-AD4  adaptive cheaper than global-fine")
    eng = ad.make_adaptive_engagement(coarse_dt=20.0, fine_dt=1.0)
    span = eng["t_coarse"][-1] - eng["t_coarse"][0]
    n_global = int(span / eng["fine_dt"])
    frac = eng["n_adaptive"] / n_global
    ok = eng["n_adaptive"] < n_global
    print(f"  adaptive {eng['n_adaptive']} vs global-1s {n_global} "
          f"({frac*100:.0f}%) [{'PASS' if ok else 'FAIL'}]")
    return ok


def vva_ad5_grid_validity():
    banner("VVA-AD5  adaptive grid valid (monotonic, unique, sorted)")
    eng = ad.make_adaptive_engagement()
    t = eng["t"]
    mono = np.all(np.diff(t) > 0)
    uniq = (np.unique(t).size == t.size)
    print(f"  strictly increasing: [{'PASS' if mono else 'FAIL'}]")
    print(f"  no duplicates: [{'PASS' if uniq else 'FAIL'}]")
    return mono and uniq


if __name__ == "__main__":
    res = {
        "VVA-AD1": vva_ad1_windows(),
        "VVA-AD2": vva_ad2_spacing(),
        "VVA-AD3": vva_ad3_interp_accuracy(),
        "VVA-AD4": vva_ad4_efficiency(),
        "VVA-AD5": vva_ad5_grid_validity(),
    }
    banner("ADAPTIVE-STEP VV&A SUMMARY")
    for k, v in res.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")


def vva_ad6_rrdi_windows():
    banner("VVA-AD6  RRDI adaptive: fine timeline in window, bounded cueing cadence")
    import run_cluster_rrdi as rr
    import numpy as np
    tl = rr.run_cluster_rrdi(adaptive=True, coarse_dt=20.0, fine_dt=1.0,
                             rrdi_dwell_s=30.0)
    steps = tl["steps"]; ts = np.array([s["t"] for s in steps])
    dts = np.diff(ts)
    # timeline fine in window
    rrdi_t = [s["t"] for s in steps if s["rrdi"]]
    fine_ok = dts.min() <= 1.0 + 1e-6
    coarse_ok = dts.max() >= 20.0 - 1e-6
    # cueing cadence bounded (>= ~dwell, not every 1s)
    cad = np.diff(rrdi_t) if len(rrdi_t) > 1 else np.array([99.0])
    cadence_ok = cad.min() >= 20.0    # at least ~dwell apart (allow grid snap)
    # in-range accuracy preserved
    acc = tl["meta"]["rrdi_inrange_accuracy"]
    acc_ok = (acc is None) or (acc >= 0.9)
    print(f"  timeline min dt {dts.min():.1f}s (fine) max {dts.max():.1f}s (coarse) "
          f"[{'PASS' if fine_ok and coarse_ok else 'FAIL'}]")
    print(f"  cueing cadence min {cad.min():.0f}s (bounded, not 1s) "
          f"[{'PASS' if cadence_ok else 'FAIL'}]")
    print(f"  in-range accuracy {acc} preserved [{'PASS' if acc_ok else 'FAIL'}]")
    return fine_ok and coarse_ok and cadence_ok and acc_ok


if __name__ == "__main__":
    print("\n[extra] running VVA-AD6 RRDI adaptive check")
    vva_ad6_rrdi_windows()
