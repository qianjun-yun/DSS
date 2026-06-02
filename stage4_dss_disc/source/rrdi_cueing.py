"""
RRDI cueing chain (Stage-4 thickening step 2).

Architecture: passive channel -> candidate list -> RRDI per-object illumination
-> tumbling-rate measurement -> inertia inversion -> fused discrimination.

This is the step that upgrades discrimination from "counting blobs" (passive
focal-plane data association) to "identifying which object is the real
warhead" (active inertia-based classification).

Physics chain per object:
  1. CUEING: passive channel hands RRDI an angular position + slant range +
     range-rate for each detected blob. RRDI slews its narrow beam to that cue.
  2. CARRIER-DOPPLER COMPENSATION: the bulk range-rate (km/s) is removed using
     the cued range-rate, leaving only the target's self micro-Doppler (the
     tumbling signature). Compensation residual is modeled.
  3. COHERENT ILLUMINATION: RRDI measures the micro-Doppler spread, capped by
     the rotation-limited coherent time (max_coherent_time). From fD_max it
     recovers omega_perp.
  4. INERTIA INVERSION: under a known/assumed separation impulse statistic,
     the measured tumbling rate inverts to an inferred transverse inertia
     I_inferred ~ dL / omega. Because dL is bounded by the common separation
     hardware, a slow tumbler implies HIGH inertia -> high mass -> RV-class;
     a fast tumbler implies LOW inertia -> decoy-class.
  5. CLASSIFICATION: compare inferred inertia (equivalently, measured tumbling
     rate under common-impulse assumption) against the RV-consistency band.

  FUSION: the passive channel already gives a thermal-consistency flag (T_eq /
  two-color). The active channel gives an inertia-consistency flag. An object is
  declared RV only if BOTH are consistent (or per a configurable fusion rule).

Scope: single DSS satellite, one RRDI beam time-shared across candidates. A
per-object dwell-time budget is modeled (the beam can only visit so many
candidates per unit time). All canonical/survey-anchored parameters.

All SI, ECI frame for geometry; body frame for inertia.
"""

import numpy as np
import active_sensor as ac
import attitude_dynamics as att
import release_dynamics as rel
import two_color as tc
import thermal_model as thm


# RRDI cueing/dwell parameters (canonical)
DEFAULT_CUEING = {
    "dwell_time_s": 0.5,          # coherent dwell per candidate
    "slew_time_s": 0.2,           # beam slew + settle between candidates
    "doppler_comp_residual_frac": 0.02,  # residual fraction of bulk range-rate left after compensation
    "assumed_impulse": 5.0,       # assumed common separation impulse (N.s) for inertia inversion
    "assumed_tipoff_sigma": 0.02, # assumed tip-off arm sigma (m)
    "rv_tumble_band_rpm": 0.30,   # tumbling-rate band (rpm) consistent with RV-class inertia
}


def inferred_transverse_inertia(omega_perp_mag, impulse, tipoff_sigma):
    """Invert measured tumbling rate to an inferred transverse inertia.

    Under common separation hardware, the angular-momentum impulse magnitude is
    ~ dL = impulse * tipoff_sigma (a representative moment-arm product). Then
        I_perp ~ dL / omega_perp.
    A slow tumbler -> large inferred inertia (RV-class); fast -> small (decoy).
    """
    dL_repr = impulse * tipoff_sigma
    if omega_perp_mag <= 0:
        return np.inf
    return dL_repr / omega_perp_mag


def rv_consistency_band_inertia(rv, impulse, tipoff_sigma, band_rpm):
    """Inertia threshold separating RV-class (slow tumble) from decoy-class.
    An object is RV-consistent if its inferred inertia exceeds the inertia that
    would produce the band-edge tumbling rate."""
    omega_band = band_rpm * 2 * np.pi / 60.0      # rpm -> rad/s
    dL_repr = impulse * tipoff_sigma
    return dL_repr / omega_band                    # inertia at band edge


def illuminate_object(obj, los_inertial, R, range_rate, q0=None,
                      p_active=None, cue=None, seed=0, w0=None):
    """RRDI illuminates one cued object; returns measurement dict.

    Models: carrier-Doppler compensation residual, rotation-capped coherent
    integration, omega_perp recovery, inertia inversion.

    w0 : if provided, the object's PERSISTENT post-deployment body rate (rad/s).
         This is the physically correct usage -- tumbling is set once at
         separation and evolves deterministically, not re-drawn each look. If
         None, a representative rate is drawn from common-impulse statistics
         (used only for the standalone self-test).
    """
    if p_active is None:
        p_active = ac.DEFAULT_ACTIVE
    if cue is None:
        cue = DEFAULT_CUEING
    if q0 is None:
        q0 = np.array([1.0, 0, 0, 0])
    rng = np.random.default_rng(seed)

    if w0 is None:
        dL = rel.sample_dL_population(1, cue["assumed_impulse"],
                                      cue["assumed_tipoff_sigma"], rng=rng)[0]
        w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
    # propagate attitude over the dwell
    att_res = att.solve_attitude(obj.inertia, w0,
                                 t_span=(0, cue["dwell_time_s"]), q0=q0)

    # RRDI image quality at this slant range
    iq = ac.rrdi_image_quality(obj, att_res, los_inertial, R, p=p_active)

    # carrier-Doppler compensation: the bulk range-rate would swamp the micro-
    # Doppler; after compensation a residual remains. Model the residual as a
    # spurious omega contribution (fraction of bulk converted to apparent rate).
    # Here we keep the measured w_perp but flag if residual dominates.
    lam = p_active["lam"]
    # bulk Doppler (Hz) and residual after compensation
    f_bulk = 2 * abs(range_rate) / lam
    f_residual = cue["doppler_comp_residual_frac"] * f_bulk
    # micro-Doppler signal extent (Hz)
    fD_max = iq["fD_max_Hz"]
    comp_ok = bool(fD_max > f_residual)   # micro-Doppler must rise above residual

    w_meas = iq["w_perp_estimated"]
    I_inferred = inferred_transverse_inertia(w_meas, cue["assumed_impulse"],
                                             cue["assumed_tipoff_sigma"])
    tumble_rpm = w_meas * 60 / (2 * np.pi)

    return {
        "name": obj.name,
        "SNR": float(np.atleast_1d(iq["SNR"])[0]),
        "detectable": bool(iq["detectable"]),
        "image_resolvable": bool(iq["image_resolvable"]),
        "w_perp_true": float(iq["w_perp_true"]),
        "w_perp_measured": float(w_meas),
        "tumble_rpm": float(tumble_rpm),
        "I_inferred": float(I_inferred),
        "I_true_perp": float(obj.inertia[0]),
        "fD_max_Hz": float(fD_max),
        "f_residual_Hz": float(f_residual),
        "doppler_comp_ok": comp_ok,
    }


def classify_object(meas, rv_band_inertia, passive_thermal_ok):
    """Fuse active inertia consistency + passive thermal consistency.

    active_rv = inferred inertia >= RV band edge (slow tumble => heavy => RV)
    passive_rv = thermal consistency flag from passive channel
    Declared RV only if BOTH consistent (conservative AND fusion).
    """
    active_rv = bool(meas["I_inferred"] >= rv_band_inertia and meas["detectable"])
    fused_rv = bool(active_rv and passive_thermal_ok)
    return {"active_rv": active_rv, "passive_rv": bool(passive_thermal_ok),
            "declared_rv": fused_rv}


def passive_thermal_consistency(obj, rv_ref_Teq, rv_ref_R21, tol_T=0.10, tol_R=0.10):
    """Passive thermal-consistency flag: does the object's T_eq and two-color
    ratio match RV-class within tolerance? (custody/initial-sort function)."""
    T_eq = thm.equilibrium_temperature(obj.thermal_node())
    R21, _, _ = tc.feat_D7_two_color(obj)
    t_ok = abs(T_eq - rv_ref_Teq) / rv_ref_Teq < tol_T
    r_ok = abs(R21 - rv_ref_R21) / rv_ref_R21 < tol_R
    return bool(t_ok and r_ok), {"T_eq": T_eq, "R21": R21}


def run_cueing_chain(cluster_objs, geo_per_obj, rv_ref, p_active=None,
                     cue=None, seed=0, w0_list=None):
    """Run the full cueing chain over a cluster at one engagement snapshot.

    cluster_objs : list of objects (object 0 = true RV)
    geo_per_obj  : list of dicts with 'R','los','range_rate','detected' per obj
    rv_ref       : dict with 'Teq','R21','inertia' for the canonical RV reference
    w0_list      : optional list of persistent post-deployment body rates (rad/s)
                   per object. Physically correct usage (set once at separation).
    Returns per-object measurement + classification, and a dwell-budget summary.
    """
    if cue is None:
        cue = DEFAULT_CUEING
    rv_band_I = rv_consistency_band_inertia_from_ref(rv_ref, cue)

    candidates = [i for i, g in enumerate(geo_per_obj) if g["detected"]]
    per_obj_time = cue["dwell_time_s"] + cue["slew_time_s"]
    total_time = len(candidates) * per_obj_time

    results = []
    for i in candidates:
        obj = cluster_objs[i]
        g = geo_per_obj[i]
        w0 = w0_list[i] if w0_list is not None else None
        meas = illuminate_object(obj, g["los"], g["R"], g["range_rate"],
                                 p_active=p_active, cue=cue, seed=seed + i, w0=w0)
        p_ok, p_info = passive_thermal_consistency(obj, rv_ref["Teq"], rv_ref["R21"])
        cls = classify_object(meas, rv_band_I, p_ok)
        results.append({"idx": i, "meas": meas, "passive": p_info,
                        "classify": cls, "is_true_rv": (i == 0)})
    return {"results": results, "rv_band_inertia": rv_band_I,
            "n_candidates": len(candidates), "dwell_total_s": total_time,
            "per_obj_time_s": per_obj_time}


def rv_consistency_band_inertia_from_ref(rv_ref, cue):
    omega_band = cue["rv_tumble_band_rpm"] * 2 * np.pi / 60.0
    dL_repr = cue["assumed_impulse"] * cue["assumed_tipoff_sigma"]
    return dL_repr / omega_band


if __name__ == "__main__":
    from objects import canonical_RV
    from objects_ext import all_stage3_objects
    import thermal_model as thm

    objs = all_stage3_objects()
    rv = objs[0]
    rv_R21, rv_Teq, _ = tc.feat_D7_two_color(rv)
    rv_ref = {"Teq": rv_Teq, "R21": rv_R21, "inertia": rv.inertia[0]}

    # fake geometry: all detected, same slant range, modest range-rate
    geo = [{"R": 1000e3, "los": np.array([1.0, 0, 0]), "range_rate": 2000.0,
            "detected": True} for _ in objs]

    out = run_cueing_chain(objs, geo, rv_ref, seed=1)
    print("RRDI CUEING CHAIN — per-object discrimination\n")
    print(f"RV-consistency inertia band edge = {out['rv_band_inertia']:.3f} kg.m^2")
    print(f"candidates serviced = {out['n_candidates']}, "
          f"dwell budget = {out['dwell_total_s']:.1f} s "
          f"({out['per_obj_time_s']:.1f} s/object)\n")
    print(f"{'object':26s} {'tumble':>7s} {'I_inf':>7s} {'I_true':>7s} "
          f"{'act':>4s} {'pas':>4s} {'RV?':>4s} {'truth':>6s}")
    for r in out["results"]:
        m = r["meas"]; c = r["classify"]
        print(f"{m['name']:26s} {m['tumble_rpm']:6.2f}r {m['I_inferred']:7.3f} "
              f"{m['I_true_perp']:7.3f} "
              f"{'Y' if c['active_rv'] else '.':>4s} "
              f"{'Y' if c['passive_rv'] else '.':>4s} "
              f"{'RV' if c['declared_rv'] else 'dec':>4s} "
              f"{'RV' if r['is_true_rv'] else 'decoy':>6s}")
    # scorecard
    correct = sum(1 for r in out["results"]
                  if r["classify"]["declared_rv"] == r["is_true_rv"])
    print(f"\nclassification: {correct}/{len(out['results'])} correct")
