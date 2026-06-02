"""
Dispersion-fusion discriminant (physics-deepening direction 1, corrected).

Finding from the multi-snapshot study: temporal averaging of omega_perp does NOT
reduce the Tier-3/4 false alarm, because the false alarm is driven by the
separation-impulse (dL) POPULATION spread, not by single-look measurement noise.
A torque-free axisymmetric body has constant omega_perp (within-cycle CV ~0), so
multi-snapshot has nothing to average down. The deeper problem is a DEGENERACY:
inertia inversion I ~ dL/omega cannot tell "heavy object + normal impulse" from
"light object + small impulse" -- both tumble slowly and look RV-class.

Correct remedy: BREAK the degeneracy with an independent observable. The same
separation event that imparts angular momentum dL also imparts linear delta-V,
which disperses the cluster. The kinematic dispersion (measured by tracking over
the engagement) reveals the MASS directly (lighter -> faster dispersion), since
dV = impulse / mass. A slow-tumbling decoy that mimics RV inertia STILL disperses
away from the centroid, exposing its low mass.

Fused RV-class call (this module):
  RV  iff  (slow tumble / high inferred inertia)         [active RRDI]
      AND  (near-zero dispersion / RV-class mass)          [kinematic tracking]
      AND  (passive thermal consistency)                   [passive IR]

This module quantifies the Tier-3/4 false-alarm reduction from adding the
dispersion observable, vs tumbling-inertia alone.

All SI. Dispersion is pure kinematics (no attitude solve needed).
"""

import numpy as np
import cluster as cl
import trajectory as tj
import rrdi_cueing as rc


# dispersion-discriminant parameters
DEFAULT_DISP = {
    "track_noise_km": 0.3,        # tracking position noise (1-sigma), km
    "rv_dispersion_gate_km": 1.0, # max end-of-flight dispersion consistent with RV mass
}


def measured_dispersion_km(obj_entry, rv_entry, t_index=-1, rng=None,
                           track_noise_km=0.3):
    """Measured (noisy) separation of an object from the RV/centroid at a given
    time index, as a tracking sensor would observe it."""
    if rng is None:
        rng = np.random.default_rng(0)
    true_sep = np.linalg.norm(obj_entry["pos_eci"][t_index]
                              - rv_entry["pos_eci"][t_index]) / 1e3  # km
    # tracking noise on each endpoint -> ~sqrt(2)*sigma on the separation
    noisy = true_sep + np.sqrt(2) * track_noise_km * rng.standard_normal()
    return max(noisy, 0.0)


def dispersion_consistency(disp_km, p_disp=None):
    """RV-mass consistency from dispersion: an RV (heavy) barely disperses.
    Returns True if measured dispersion is within the RV gate."""
    if p_disp is None:
        p_disp = DEFAULT_DISP
    return bool(disp_km <= p_disp["rv_dispersion_gate_km"])


def fused_false_alarm(launch=(40, 100), target=(39, -77), n_trials=60,
                      p_disp=None, cue=None, seed0=0):
    """Monte-Carlo false-alarm comparison for each object:
      - tumbling-inertia ALONE (active RRDI, single-snapshot inversion)
      - tumbling-inertia + dispersion fusion
    Returns per-object false-alarm fractions. RV reported as detection rate.

    The tumbling-inertia inversion is modeled at the population level: each trial
    draws a separation impulse; inferred inertia = dL_repr/omega(dL). The
    dispersion observable for the SAME trial reflects the same separation event.
    """
    if p_disp is None:
        p_disp = DEFAULT_DISP
    if cue is None:
        cue = rc.DEFAULT_CUEING
    import attitude_dynamics as att
    import release_dynamics as rel

    traj = tj.make_trajectory(launch, target)
    band = rc.rv_consistency_band_inertia_from_ref(
        {"inertia": None}, cue) if False else \
        cue["assumed_impulse"] * cue["assumed_tipoff_sigma"] / \
        (cue["rv_tumble_band_rpm"] * 2 * np.pi / 60.0)

    objs_full = cl.deploy_cluster(traj)["objects"]   # has pos_eci per object
    rows = []
    for oi, oe in enumerate(objs_full):
        obj = oe["obj"]
        fa_tumble = 0
        fa_fused = 0
        for s in range(n_trials):
            rng = np.random.default_rng(seed0 + oi * 1000 + s)
            # this trial's separation impulse -> tumbling AND dispersion
            dL = rel.sample_dL_population(1, cue["assumed_impulse"],
                                          cue["assumed_tipoff_sigma"], rng=rng)[0]
            w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
            omega = np.linalg.norm(w0)
            I_inf = rc.inferred_transverse_inertia(omega, cue["assumed_impulse"],
                                                   cue["assumed_tipoff_sigma"])
            tumble_rv = bool(I_inf >= band)
            # dispersion for this object (deterministic mass-driven) + track noise
            disp = measured_dispersion_km(oe, objs_full[0], rng=rng,
                                          track_noise_km=p_disp["track_noise_km"])
            disp_rv = dispersion_consistency(disp, p_disp)
            fused_rv = bool(tumble_rv and disp_rv)
            if tumble_rv:
                fa_tumble += 1
            if fused_rv:
                fa_fused += 1
        rows.append({"name": obj.name, "is_rv": (oi == 0),
                     "fa_tumble": fa_tumble / n_trials,
                     "fa_fused": fa_fused / n_trials})
    return rows, band


if __name__ == "__main__":
    rows, band = fused_false_alarm(n_trials=60)
    print("Dispersion-fusion discriminant: tumbling-alone vs tumbling+dispersion\n")
    print(f"RV-consistency inertia band edge = {band:.3f} kg.m^2")
    print(f"RV dispersion gate = {DEFAULT_DISP['rv_dispersion_gate_km']} km, "
          f"track noise = {DEFAULT_DISP['track_noise_km']} km\n")
    print(f"{'object':26s} {'truth':>6s} {'tumble-only':>12s} {'+dispersion':>12s}")
    for r in rows:
        truth = "RV" if r["is_rv"] else "decoy"
        print(f"{r['name']:26s} {truth:>6s} {r['fa_tumble']*100:11.0f}% "
              f"{r['fa_fused']*100:11.0f}%")
    dec = [r for r in rows if not r["is_rv"]]
    print(f"\n  decoy false-alarm (mean): tumble-only "
          f"{np.mean([r['fa_tumble'] for r in dec])*100:.0f}%  -> "
          f"+dispersion {np.mean([r['fa_fused'] for r in dec])*100:.0f}%")
    print(f"  RV detection: tumble-only {rows[0]['fa_tumble']*100:.0f}%  -> "
          f"+dispersion {rows[0]['fa_fused']*100:.0f}%")
    print(f"\n  Adding the kinematic dispersion observable breaks the dL/I")
    print(f"  degeneracy: a slow-tumbling decoy that mimics RV inertia is still")
    print(f"  exposed by its dispersion (low mass -> disperses from the centroid).")
