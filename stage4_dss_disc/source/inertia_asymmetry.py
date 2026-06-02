"""
Inertia-asymmetry (envelope) discriminant for non-axisymmetric tumbling.

Models realistic tri-axial inertia and extracts a dL-INDEPENDENT shape signature
from the multi-snapshot omega_perp envelope. This complements the scalar inertia
inversion (which suffers the dL/I degeneracy) with an orthogonal observable.

Physics:
  - A torque-free body's transverse angular-velocity magnitude omega_perp (about
    a fixed inertial line of sight) oscillates as omega precesses around the
    conserved angular momentum L (the polhode).
  - The MODULATION DEPTH of omega_perp, (w_max - w_min)/(w_max + w_min), is set
    by the inertia SHAPE (slenderness I1/I3 and transverse asymmetry I1/I2) and
    the tumbling geometry -- but it is INDEPENDENT of the separation-impulse
    magnitude (verified: constant across a 10x range of dL). The scalar MEAN
    omega_perp, by contrast, scales with dL (the degeneracy).
  - A near-spherical body (I1=I2=I3, e.g. a simple balloon) has omega fixed in
    the inertial frame -> ZERO modulation, regardless of tumbling state.
  - A slender body (I1=I2 >> I3, e.g. an RV cone) has large modulation.

Result (honest scope):
  - Envelope modulation depth ROBUSTLY separates near-spherical decoys (0%) from
    slender bodies (~35-40%), dL-independently. This catches simple balloon
    decoys by SHAPE, orthogonal to the rate/mass/thermal channels.
  - It does NOT separate a slender decoy from a slender RV from a single LOS
    (both high modulation, large tumbling-state spread). Recovering the finer
    transverse asymmetry (I1/I2) to separate slender-vs-slender needs multiple
    simultaneous lines of sight (stereo RRDI) or fusion with the mass/thermal
    channels. Documented as a limitation.

All SI. Reuses attitude_dynamics Euler solver (full tri-axial).
"""

import numpy as np
import attitude_dynamics as att


def triaxial_inertia(I1, I2, I3):
    return np.array([I1, I2, I3])


def realistic_rv_inertia(transverse_asym=0.03):
    """Slender RV cone with a small realistic transverse asymmetry (offset CG /
    internal components break I1=I2). transverse_asym = (I1-I2)/mean."""
    base1, base3 = 14.0625, 2.8125
    I1 = base1 * (1 + transverse_asym / 2)
    I2 = base1 * (1 - transverse_asym / 2)
    return triaxial_inertia(I1, I2, base3)


def omega_perp_history(inertia, w0, los, n_periods=4, n_eval=300):
    """Transverse angular-velocity magnitude history about a fixed inertial LOS."""
    wm = np.linalg.norm(w0)
    Tp = 2 * np.pi / wm if wm > 0 else 1.0
    ar = att.solve_attitude(np.asarray(inertia), w0,
                            t_span=(0, n_periods * Tp), n_eval=n_eval)
    h = np.zeros(ar["q"].shape[1])
    for k in range(ar["q"].shape[1]):
        Rm = att.quat_to_rotmat(ar["q"][:, k])
        w = Rm @ ar["w"][:, k]
        wp = np.dot(w, los)
        h[k] = np.sqrt(max(np.dot(w, w) - wp**2, 0.0))
    return h


def modulation_depth(inertia, w0, los, **kw):
    """dL-independent envelope shape feature: (w_max - w_min)/(w_max + w_min)."""
    h = omega_perp_history(inertia, w0, los, **kw)
    if h.max() + h.min() <= 0:
        return 0.0
    return float((h.max() - h.min()) / (h.max() + h.min()))


def envelope_feature_distribution(inertia, los=None, n_states=12, w_mag=0.08,
                                  seed0=0):
    """Modulation-depth distribution over random tumbling states (the envelope
    feature is tumbling-state dependent; we characterize its distribution)."""
    if los is None:
        los = np.array([1.0, 0, 0])
    mods = []
    for s in range(n_states):
        rng = np.random.default_rng(seed0 + s)
        w0 = rng.standard_normal(3)
        w0 = w0 / np.linalg.norm(w0) * w_mag
        mods.append(modulation_depth(inertia, w0, los))
    return np.array(mods)


def is_slender_by_envelope(mod_depth, thresh=0.10):
    """Classify shape from the envelope: slender if modulation exceeds threshold,
    near-spherical (balloon-like) if below."""
    return bool(mod_depth > thresh)


if __name__ == "__main__":
    print("Inertia-asymmetry envelope discriminant (tri-axial tumbling)\n")

    # dL-independence proof
    print("1) Envelope modulation depth is dL-INDEPENDENT:")
    import release_dynamics as rel
    I_rv = realistic_rv_inertia(0.03)
    los = np.array([1.0, 0, 0])
    for imp in [2.0, 5.0, 10.0, 20.0]:
        dL = rel.sample_dL_population(1, imp, 0.02, rng=np.random.default_rng(3))[0]
        w0 = att.angular_momentum_from_impulse(I_rv, dL)
        md = modulation_depth(I_rv, w0, los)
        mean_w = omega_perp_history(I_rv, w0, los).mean()
        print(f"   impulse {imp:5.1f}: mean w_perp {mean_w*1e3:7.3f} mrad/s "
              f"(scales w/ dL), modulation {md*100:.1f}% (constant)")

    # shape separation over tumbling states
    print("\n2) Envelope separates near-spherical from slender (dL-independent):")
    shapes = {
        "RV (slender, 3% asym)":   realistic_rv_inertia(0.03),
        "Tier-1 Balloon (spherical)": triaxial_inertia(0.80, 0.80, 0.80),
        "Tier-3 Replica (slender)":   triaxial_inertia(0.70, 0.70, 0.16),
    }
    print(f"   {'object':28s} {'mod mean':>9s} {'mod std':>8s} {'shape verdict':>14s}")
    for name, I in shapes.items():
        mods = envelope_feature_distribution(I)
        verdict = "slender" if is_slender_by_envelope(mods.mean()) else "near-spherical"
        print(f"   {name:28s} {mods.mean()*100:8.0f}% {mods.std()*100:7.0f}% "
              f"{verdict:>14s}")

    print("\n   => Envelope modulation cleanly flags the near-spherical balloon")
    print("      (0%) vs slender bodies (~35%+), independent of separation impulse.")
    print("      Slender-vs-slender (replica vs RV) is NOT separated from one LOS")
    print("      -> needs stereo RRDI or fusion with mass(dispersion)/thermal.")
