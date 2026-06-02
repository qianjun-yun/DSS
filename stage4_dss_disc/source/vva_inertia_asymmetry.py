"""
VV&A for the inertia-asymmetry (envelope) discriminant.

VVA-A1  tri-axial Euler dynamics: angular momentum & energy conserved
VVA-A2  envelope modulation depth is dL-INDEPENDENT (constant across impulse)
        while mean omega_perp scales with impulse
VVA-A3  near-spherical body has ~0 modulation for ALL tumbling states
        (omega fixed in inertial frame); slender body has large modulation
VVA-A4  envelope cleanly separates spherical (balloon) from slender (RV/replica)
VVA-A5  HONEST LIMITATION: single-LOS harmonic content does NOT robustly
        separate slender-vs-slender (tumbling-state spread swamps the signal)
        -> recorded as a limitation motivating stereo / fusion.
"""

import numpy as np
import attitude_dynamics as att
import inertia_asymmetry as ia


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_a1_conservation():
    banner("VVA-A1  tri-axial Euler conservation")
    I = ia.realistic_rv_inertia(0.08)        # strongly tri-axial
    w0 = np.array([0.05, 0.04, 0.03])
    wm = np.linalg.norm(w0); Tp = 2*np.pi/wm
    ar = att.solve_attitude(I, w0, t_span=(0, 4*Tp), n_eval=400)
    # body-frame angular momentum magnitude and rotational energy
    Lmag = np.zeros(ar["w"].shape[1]); E = np.zeros_like(Lmag)
    for k in range(ar["w"].shape[1]):
        w = ar["w"][:, k]
        L = I * w
        Lmag[k] = np.linalg.norm(L)
        E[k] = 0.5 * np.dot(w, I*w)
    dL = (Lmag.max()-Lmag.min())/Lmag.mean()
    dE = (E.max()-E.min())/E.mean()
    print(f"  |L| drift = {dL:.2e}  [{'PASS' if dL<1e-4 else 'FAIL'}]")
    print(f"  E   drift = {dE:.2e}  [{'PASS' if dE<1e-4 else 'FAIL'}]")
    return dL < 1e-4 and dE < 1e-4


def vva_a2_dl_independence():
    banner("VVA-A2  modulation depth dL-independent; mean scales with dL")
    import release_dynamics as rel
    I = ia.realistic_rv_inertia(0.03)
    los = np.array([1.0, 0, 0])
    mods = []; means = []
    for imp in [2.0, 5.0, 10.0, 20.0]:
        dL = rel.sample_dL_population(1, imp, 0.02, rng=np.random.default_rng(3))[0]
        w0 = att.angular_momentum_from_impulse(I, dL)
        mods.append(ia.modulation_depth(I, w0, los))
        means.append(ia.omega_perp_history(I, w0, los).mean())
    mod_spread = (max(mods)-min(mods))/np.mean(mods)
    mean_ratio = max(means)/min(means)   # should be ~10x (impulse 2->20)
    print(f"  modulation depths: {[f'{m*100:.1f}%' for m in mods]}")
    print(f"  modulation spread = {mod_spread:.2e} [{'PASS' if mod_spread<0.01 else 'FAIL'}]")
    print(f"  mean omega_perp ratio (imp 20/2) = {mean_ratio:.1f}x "
          f"[{'PASS' if mean_ratio>8 else 'FAIL'}] (confirms mean is dL-dependent)")
    return mod_spread < 0.01 and mean_ratio > 8


def vva_a3_spherical_zero():
    banner("VVA-A3  near-spherical -> ~0 modulation for all tumbling states")
    sph = ia.triaxial_inertia(0.80, 0.80, 0.80)
    mods = ia.envelope_feature_distribution(sph, n_states=10)
    print(f"  spherical modulation: mean {mods.mean()*100:.2f}%, max {mods.max()*100:.2f}% "
          f"[{'PASS' if mods.max()<0.02 else 'FAIL'}]")
    return mods.max() < 0.02


def vva_a4_shape_separation():
    banner("VVA-A4  envelope separates spherical from slender")
    sph = ia.triaxial_inertia(0.80, 0.80, 0.80)
    slender_rv = ia.realistic_rv_inertia(0.03)
    slender_rep = ia.triaxial_inertia(0.70, 0.70, 0.16)
    m_sph = ia.envelope_feature_distribution(sph, n_states=10).mean()
    m_rv = ia.envelope_feature_distribution(slender_rv, n_states=10).mean()
    m_rep = ia.envelope_feature_distribution(slender_rep, n_states=10).mean()
    sep = (m_sph < 0.10) and (m_rv > 0.20) and (m_rep > 0.20)
    print(f"  spherical {m_sph*100:.0f}% | slender RV {m_rv*100:.0f}% | "
          f"slender replica {m_rep*100:.0f}%")
    print(f"  spherical vs slender cleanly separated: [{'PASS' if sep else 'FAIL'}]")
    return sep


def vva_a5_slender_limitation():
    banner("VVA-A5  HONEST LIMITATION: single-LOS cannot separate slender-vs-slender")
    # show RV (tri-axial) and replica (axisym) modulation distributions overlap
    rv = ia.realistic_rv_inertia(0.03)
    rep = ia.triaxial_inertia(0.70, 0.70, 0.16)
    m_rv = ia.envelope_feature_distribution(rv, n_states=12)
    m_rep = ia.envelope_feature_distribution(rep, n_states=12)
    # overlap: their ranges overlap heavily -> not separable
    overlap = not (m_rv.min() > m_rep.max() or m_rep.min() > m_rv.max())
    print(f"  RV mod  {m_rv.mean()*100:.0f}% +/- {m_rv.std()*100:.0f}%, "
          f"replica mod {m_rep.mean()*100:.0f}% +/- {m_rep.std()*100:.0f}%")
    print(f"  distributions overlap (NOT separable from one LOS): "
          f"[{'PASS (limitation confirmed)' if overlap else 'UNEXPECTED'}]")
    print(f"  => slender-vs-slender needs stereo RRDI or fusion with")
    print(f"     mass(dispersion)/thermal channels. Documented honestly.")
    return overlap


if __name__ == "__main__":
    results = {
        "VVA-A1": vva_a1_conservation(),
        "VVA-A2": vva_a2_dl_independence(),
        "VVA-A3": vva_a3_spherical_zero(),
        "VVA-A4": vva_a4_shape_separation(),
        "VVA-A5": vva_a5_slender_limitation(),
    }
    banner("INERTIA-ASYMMETRY VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
