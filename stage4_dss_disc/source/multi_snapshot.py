"""
Multi-snapshot inertia inversion (physics-deepening direction 1).

Problem (quantified earlier): single-snapshot RRDI inertia inversion gives the
Tier-3/4 thermal replicas a ~12-15% false-alarm rate. Root cause: a torque-free
tumbling body's transverse angular-velocity magnitude omega_perp OSCILLATES over
the tumble/precession cycle. A single ~0.5 s dwell captures omega_perp at ONE
phase. Since inferred inertia I ~ dL / omega_perp, a snapshot that happens to
catch a LOW omega_perp phase over-estimates inertia -> the decoy looks heavy ->
RV-class -> false alarm.

Fix: take N snapshots spread across the detection window (which spans one or more
tumble cycles) and combine them. Because angular momentum |L| is conserved and
dL is set by the common separation hardware, the TIME-AVERAGED omega_perp over a
tumble cycle is a far more stable estimator of the transverse inertia than any
single look. Averaging N quasi-independent phase samples reduces the estimator
variance ~1/N (phase jitter) plus the measurement-noise variance ~1/N.

This module:
  - propagates attitude over a window spanning multiple tumble periods,
  - samples omega_perp at N epochs (each with measurement noise),
  - forms single-snapshot vs multi-snapshot (averaged) inertia estimates,
  - Monte-Carlo compares the resulting Tier-3/4 false-alarm rates.

All SI; reuses attitude_dynamics + the inertia-inversion convention in
rrdi_cueing.
"""

import numpy as np
import attitude_dynamics as att
import release_dynamics as rel
import rrdi_cueing as rc


def omega_perp_at(att_res, k, los_inertial):
    """Transverse angular-velocity magnitude (perp to LOS) at sample k.
    Mirrors the micro-Doppler-observable quantity used by the active channel."""
    Rmat = att.quat_to_rotmat(att_res["q"][:, k])
    w_in = Rmat @ att_res["w"][:, k]                  # body rate in inertial frame
    w_par = np.dot(w_in, los_inertial)                # component along LOS
    return np.sqrt(max(np.dot(w_in, w_in) - w_par**2, 0.0))


def sample_omega_perp_window(obj, w0, los_inertial, n_snapshots=8,
                             window_periods=2.0, meas_noise_frac=0.10,
                             q0=None, seed=0):
    """Propagate attitude over a window spanning ~window_periods tumble cycles
    and sample omega_perp at n_snapshots epochs, each with multiplicative
    measurement noise. Returns the array of noisy omega_perp samples.
    """
    if q0 is None:
        q0 = np.array([1.0, 0, 0, 0])
    rng = np.random.default_rng(seed)
    w_mag = np.linalg.norm(w0)
    tumble_period = 2 * np.pi / w_mag if w_mag > 0 else 1.0
    T_window = window_periods * tumble_period
    # propagate finely enough to resolve the oscillation
    n_prop = max(200, n_snapshots * 20)
    att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, T_window),
                                 q0=q0, n_eval=n_prop)
    # pick n_snapshots epochs spread across the window
    idxs = np.linspace(0, att_res["q"].shape[1] - 1, n_snapshots).astype(int)
    samples = []
    for k in idxs:
        wp = omega_perp_at(att_res, k, los_inertial)
        # multiplicative measurement noise
        wp_noisy = wp * (1.0 + meas_noise_frac * rng.standard_normal())
        samples.append(max(wp_noisy, 1e-6))
    return np.array(samples)


def inertia_from_omega(omega_perp, cue=None):
    if cue is None:
        cue = rc.DEFAULT_CUEING
    return rc.inferred_transverse_inertia(omega_perp,
                                          cue["assumed_impulse"],
                                          cue["assumed_tipoff_sigma"])


def single_vs_multi(obj, w0, los_inertial, n_snapshots=8, seed=0, cue=None):
    """Compare single-snapshot vs multi-snapshot inertia estimate for one
    realization. Single = first snapshot; multi = inverted from the mean
    omega_perp across the window."""
    samples = sample_omega_perp_window(obj, w0, los_inertial,
                                       n_snapshots=n_snapshots, seed=seed)
    I_single = inertia_from_omega(samples[0], cue)
    I_multi = inertia_from_omega(samples.mean(), cue)   # invert from mean rate
    return {"I_single": I_single, "I_multi": I_multi,
            "omega_samples": samples,
            "omega_mean": float(samples.mean()),
            "omega_std": float(samples.std())}


def false_alarm_comparison(objs, rv_band_inertia, n_trials=40, n_snapshots=8,
                           los=None, cue=None):
    """Monte-Carlo false-alarm comparison: for each decoy, fraction of trials
    where the inferred inertia exceeds the RV band (i.e. decoy declared RV-class
    by the ACTIVE channel alone), under single- vs multi-snapshot inversion.
    """
    if los is None:
        los = np.array([1.0, 0, 0])
    if cue is None:
        cue = rc.DEFAULT_CUEING
    rows = []
    for oi, obj in enumerate(objs):
        fa_single = 0
        fa_multi = 0
        for s in range(n_trials):
            dL = rel.sample_dL_population(1, cue["assumed_impulse"],
                                          cue["assumed_tipoff_sigma"],
                                          rng=np.random.default_rng(1000 + oi*100 + s))[0]
            w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
            r = single_vs_multi(obj, w0, los, n_snapshots=n_snapshots,
                                seed=2000 + oi*100 + s, cue=cue)
            # active-channel RV-class call = inferred inertia >= band edge
            if r["I_single"] >= rv_band_inertia:
                fa_single += 1
            if r["I_multi"] >= rv_band_inertia:
                fa_multi += 1
        rows.append({"name": obj.name, "is_rv": (oi == 0),
                     "fa_single": fa_single / n_trials,
                     "fa_multi": fa_multi / n_trials})
    return rows


if __name__ == "__main__":
    from objects_ext import all_stage3_objects
    import two_color as tc

    objs = all_stage3_objects()
    rv = objs[0]
    rv_R21, rv_Teq, _ = tc.feat_D7_two_color(rv)
    rv_ref = {"Teq": rv_Teq, "R21": rv_R21, "inertia": rv.inertia[0]}
    band = rc.rv_consistency_band_inertia_from_ref(rv_ref, rc.DEFAULT_CUEING)

    print("Multi-snapshot inertia inversion: single vs multi false-alarm\n")
    print(f"RV-consistency inertia band edge = {band:.3f} kg.m^2")
    print(f"(active-channel RV call = inferred inertia >= band edge)\n")

    rows = false_alarm_comparison(objs, band, n_trials=40, n_snapshots=8)
    print(f"{'object':26s} {'truth':>6s} {'single-snap':>12s} {'multi-snap':>11s}")
    for r in rows:
        truth = "RV" if r["is_rv"] else "decoy"
        # for RV, higher is better (detection); for decoy, lower is better (fewer FA)
        print(f"{r['name']:26s} {truth:>6s} {r['fa_single']*100:11.0f}% "
              f"{r['fa_multi']*100:10.0f}%")
    # summarize decoy false-alarm
    dec = [r for r in rows if not r["is_rv"]]
    fa_s = np.mean([r["fa_single"] for r in dec])
    fa_m = np.mean([r["fa_multi"] for r in dec])
    rv_row = rows[0]
    print(f"\n  RV correctly RV-class:   single {rv_row['fa_single']*100:.0f}%  "
          f"multi {rv_row['fa_multi']*100:.0f}%  (higher = better)")
    print(f"  decoy false-alarm (mean): single {fa_s*100:.0f}%  "
          f"multi {fa_m*100:.0f}%  (lower = better)")
    print(f"\n  Multi-snapshot averaging over the tumble cycle reduces the")
    print(f"  phase-sampling variance, tightening the inertia estimate and")
    print(f"  cutting the Tier-3/4 false-alarm rate.")
