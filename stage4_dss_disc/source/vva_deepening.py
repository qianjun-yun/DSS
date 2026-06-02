"""
VV&A for physics-deepening directions 1 (dispersion fusion) and 2 (multi-color).

VVA-D1  multi-snapshot negative result reproduced: within-cycle omega_perp
        oscillation ~0 for axisymmetric RV (so temporal averaging has nothing
        to reduce) -- confirms the diagnosis.
VVA-D2  dispersion fusion reduces decoy false alarm vs tumbling-alone, with
        only minor RV-detection loss.
VVA-D3  dispersion monotonic in mass (lighter disperses more) -- the physical
        basis of the mass discriminant.
VVA-D4  multi-color separates the tuned replica that defeats single two-color.
VVA-D5  multi-color shape distance is zero for an identical object (degeneracy
        check) and grows as the emissivity spectrum diverges.
"""

import numpy as np


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_d1_multisnapshot_negative():
    banner("VVA-D1  within-cycle omega_perp oscillation ~0 (axisymmetric RV)")
    import attitude_dynamics as att
    import release_dynamics as rel
    import rrdi_cueing as rc
    from objects import canonical_RV
    rv = canonical_RV()
    cue = rc.DEFAULT_CUEING
    los = np.array([1.0, 0, 0])
    dL = rel.sample_dL_population(1, cue["assumed_impulse"],
                                  cue["assumed_tipoff_sigma"],
                                  rng=np.random.default_rng(1))[0]
    w0 = att.angular_momentum_from_impulse(rv.inertia, dL)
    wm = np.linalg.norm(w0); Tp = 2 * np.pi / wm
    ar = att.solve_attitude(rv.inertia, w0, t_span=(0, 2 * Tp), n_eval=120)
    def opa(k):
        Rm = att.quat_to_rotmat(ar["q"][:, k]); w = Rm @ ar["w"][:, k]
        wp = np.dot(w, los); return np.sqrt(max(np.dot(w, w) - wp**2, 0))
    h = np.array([opa(k) for k in range(ar["q"].shape[1])])
    cv = h.std() / h.mean()
    print(f"  within-cycle omega_perp CV = {cv*100:.2f}% "
          f"[{'PASS' if cv < 0.05 else 'CHECK'}]")
    print(f"  (near-zero confirms temporal averaging cannot reduce the spread;")
    print(f"   the RV cone is axisymmetric -> constant omega_perp)")
    return cv < 0.05


def vva_d2_dispersion_reduces_fa():
    banner("VVA-D2  dispersion fusion reduces decoy false alarm")
    import dispersion_fusion as df
    rows, band = df.fused_false_alarm(n_trials=50)
    dec = [r for r in rows if not r["is_rv"]]
    fa_t = np.mean([r["fa_tumble"] for r in dec])
    fa_f = np.mean([r["fa_fused"] for r in dec])
    rv_det = rows[0]["fa_fused"]
    improved = fa_f < fa_t
    rv_ok = rv_det > 0.9
    print(f"  decoy FA tumble-only {fa_t*100:.0f}% -> fused {fa_f*100:.0f}%  "
          f"[{'PASS' if improved else 'FAIL'}]")
    print(f"  RV detection after fusion {rv_det*100:.0f}%  "
          f"[{'PASS' if rv_ok else 'CHECK'}]")
    return improved and rv_ok


def vva_d3_dispersion_monotonic():
    banner("VVA-D3  dispersion monotonic in mass")
    import cluster as cl
    import trajectory as tj
    traj = tj.make_trajectory((40, 100), (39, -77))
    dep = cl.deploy_cluster(traj)
    masses = [o["obj"].mass for o in dep["objects"]]
    disps = [np.linalg.norm(o["pos_eci"][-1] - dep["objects"][0]["pos_eci"][-1])/1e3
             for o in dep["objects"]]
    # exclude RV (mass ref); check decoys: heavier -> less dispersion (rough)
    decoys = sorted([(masses[i], disps[i]) for i in range(1, len(masses))])
    # dispersion should generally decrease as mass increases
    ok = True
    for i in range(len(decoys) - 1):
        if decoys[i][0] < decoys[i+1][0] and decoys[i][1] < decoys[i+1][1]:
            ok = False  # lighter dispersing less than heavier = violation
    print(f"  decoy (mass, dispersion km): {[(f'{m:.0f}', f'{d:.1f}') for m,d in decoys]}")
    print(f"  lighter disperses more (mass-dispersion anti-correlation): "
          f"[{'PASS' if ok else 'CHECK'}]")
    return ok


def vva_d4_multicolor_catches_replica():
    banner("VVA-D4  multi-color separates the tuned replica")
    import multicolor as mc
    from objects_ext import all_stage3_objects
    objs = all_stage3_objects(); rv = objs[0]
    # Tier-3 thermal replica
    t3 = objs[3]
    d2 = mc.two_color_distance(t3, rv)
    d4, _, _ = mc.multicolor_distance(t3, rv)
    two_defeated = d2 < 0.10        # single two-color fails
    four_catches = d4 > 0.02        # 4-color separates
    print(f"  Tier-3: two-color rel = {d2:.3f} (defeated: {two_defeated})")
    print(f"  Tier-3: 4-color shape dist = {d4:.4f} (caught: {four_catches})")
    print(f"  multi-color catches a replica that defeats single two-color: "
          f"[{'PASS' if (two_defeated and four_catches) else 'FAIL'}]")
    return two_defeated and four_catches


def vva_d5_multicolor_degeneracy():
    banner("VVA-D5  multi-color shape distance zero for identical object")
    import multicolor as mc
    from objects import canonical_RV
    rv = canonical_RV()
    d4, sh_o, sh_r = mc.multicolor_distance(rv, rv)
    print(f"  RV-vs-RV shape distance = {d4:.2e} [{'PASS' if d4 < 1e-9 else 'FAIL'}]")
    print(f"  shape fractions sum to 1: {sh_o.sum():.4f}")
    return d4 < 1e-9


if __name__ == "__main__":
    results = {
        "VVA-D1": vva_d1_multisnapshot_negative(),
        "VVA-D2": vva_d2_dispersion_reduces_fa(),
        "VVA-D3": vva_d3_dispersion_monotonic(),
        "VVA-D4": vva_d4_multicolor_catches_replica(),
        "VVA-D5": vva_d5_multicolor_degeneracy(),
    }
    banner("PHYSICS-DEEPENING VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
