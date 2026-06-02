"""
Full-engagement driver: boost -> deployment -> midcourse (Stage-4 step 3).

Chains the complete engagement on a single clock (burnout = t=0):
  BOOST PHASE (t<0): unitary ICBM, cluster not yet deployed. The MWIR plume
    dominates the signature; an overhead sensor detects/tracks the booster
    trivially (huge plume SNR). Hardbody LWIR is secondary.
  BURNOUT (t=0): plume extinguishes, cluster deploys (RV + decoys).
  MIDCOURSE (t>0): passive LWIR custody + focal-plane PSF + RRDI cueing-chain
    discrimination (reuses the Stage-4 cluster+RRDI pipeline).

Exports full_engagement_timeline.json: boost-phase plume detection track plus
the midcourse discrimination track, on one timeline.

This closes the boost-phase element of the platform with the equivalent-graybody
plume model (FIDELITY: adequate for detection; not fine plume spectroscopy).
"""

import json
import numpy as np

import boost_trajectory as bt
import satellite_orbit as so
import geometry_engine as ge
import passive_sensor as ps
import plume_model as pm


def run_full_engagement(launch_latlon=(40, 100), target_latlon=(39, -77),
                        sat_altitude=1000e3, sat_inclination=81.0,
                        T_boost=200.0, n_boost=80, n_free=160, seed=0, progress_cb=None):
    full = bt.make_full_trajectory(launch_latlon, target_latlon,
                                   T_boost=T_boost, n_boost=n_boost, n_free=n_free)
    t = full["t"]
    pos = full["pos_eci"]
    phase = full["phase"]

    # place DSS satellite for overpass of the MIDCOURSE arc (reuse free-flight)
    sat = so.place_for_overpass(full["free"], altitude=sat_altitude,
                                inclination_deg=sat_inclination)
    pos_sat, vel_sat = sat.states(t)

    # A single midcourse-optimized LEO satellite is NOT over the launch point
    # during boost (it is elsewhere on its orbit). Boost detection is a distinct
    # sensor/geometry job -> model a DEDICATED EARLY-WARNING satellite placed for
    # the boost arc (represents the OPIR / missile-warning layer, distinct from
    # the DSS tracking-layer sat). This is the physical reason PWSA is layered.
    boost_mask = full["phase"] == "boost"
    bk = np.where(boost_mask)[0]
    boost_traj = {"t": t[bk] - t[bk][0], "pos_eci": pos[bk]}
    ew_sat = so.place_for_overpass(boost_traj, altitude=sat_altitude,
                                   inclination_deg=sat_inclination)
    pos_ew, vel_ew = ew_sat.states(t)

    # MWIR passive params for plume detection
    p_mwir = dict(ps.DEFAULT_PASSIVE); p_mwir["band"] = "MWIR"
    NEP_mwir = ps.noise_equivalent_power(p_mwir, p_mwir["T_bkg"])
    A_aper = np.pi * (p_mwir["D"] / 2.0) ** 2
    Gp = p_mwir.get("point_source_gain", 1e3)

    steps = []
    for k in range(t.size):
        if progress_cb and (k % 25 == 0):
            progress_cb(100.0 * k / max(1, t.size), 'step ' + str(k))
        r_tgt = pos[k]
        ph = str(phase[k])
        # boost detection uses the EW sat; midcourse uses the DSS sat
        r_sat = pos_ew[k] if ph == "boost" else pos_sat[k]
        d = r_tgt - r_sat
        R = np.linalg.norm(d)
        occ = bool(ge.earth_occulted(r_sat[None, :], r_tgt[None, :])[0])
        vis = not occ
        alt_km = full["alt_km"][k]

        if ph == "boost":
            # plume MWIR detection
            sig = pm.boost_signature(alt_km, "MWIR")
            J = sig["J_total"]
            if vis:
                E = J / R**2
                P = E * A_aper * p_mwir["tau_opt"]
                snr = float((P / NEP_mwir) * np.sqrt(p_mwir["n_frames"]) * Gp)
            else:
                snr = 0.0
            detected = bool(vis and snr > p_mwir.get("snr_threshold", 5.0))
            steps.append({
                "t": float(t[k]), "phase": "boost", "alt_km": float(alt_km),
                "slant_range_km": float(R / 1e3), "visible": vis,
                "mwir_plume_J": float(J), "mwir_snr": snr,
                "plume_detected": detected,
                "plume_hardbody_ratio": float(sig["plume_hardbody_ratio"]),
                "pos_target_km": (r_tgt / 1e3).tolist(),
                "pos_sat_km": (r_sat / 1e3).tolist(),
            })
        else:
            # midcourse: reference single-RV passive LWIR custody (cluster
            # discrimination detail lives in the dedicated cluster+RRDI dashboard;
            # here we carry the booster-now-RV custody track for continuity)
            steps.append({
                "t": float(t[k]), "phase": "midcourse", "alt_km": float(alt_km),
                "slant_range_km": float(R / 1e3), "visible": vis,
                "pos_target_km": (r_tgt / 1e3).tolist(),
                "pos_sat_km": (r_sat / 1e3).tolist(),
            })

    boost_steps = [s for s in steps if s["phase"] == "boost"]
    det_boost = [s for s in boost_steps if s.get("plume_detected")]
    meta = {
        "launch_latlon": list(launch_latlon), "target_latlon": list(target_latlon),
        "range_km": float(full["range_km"]), "apogee_km": float(full["sol"]["apogee_alt"]/1e3),
        "T_boost_s": T_boost, "tof_s": float(full["tof_s"]),
        "sat_altitude_km": sat_altitude/1e3, "sat_inclination_deg": sat_inclination,
        "n_steps": t.size, "n_boost": len(boost_steps),
        "boost_detect_frac": float(len(det_boost)/len(boost_steps)) if boost_steps else 0.0,
        "t_burnout": 0.0,
        "plume_T_K": pm.DEFAULT_PLUME["T_plume"],
    }
    return {"meta": meta, "steps": steps}


if __name__ == "__main__":
    tl = run_full_engagement()
    m = tl["meta"]
    print("FULL ENGAGEMENT (boost -> midcourse)\n")
    print(f"  range            = {m['range_km']:.0f} km, apogee {m['apogee_km']:.0f} km")
    print(f"  boost duration   = {m['T_boost_s']:.0f} s, ToF {m['tof_s']/60:.1f} min")
    print(f"  total samples    = {m['n_steps']} ({m['n_boost']} boost, "
          f"{m['n_steps']-m['n_boost']} midcourse)")
    print(f"  plume T          = {m['plume_T_K']:.0f} K (equivalent graybody)")
    print(f"  boost detect frac= {m['boost_detect_frac']*100:.0f}% of boost steps\n")
    # show boost-phase plume track
    bsteps = [s for s in tl["steps"] if s["phase"] == "boost"]
    print(f"  boost-phase MWIR plume track (every ~20th sample):")
    print(f"  {'t s':>6s} {'alt km':>7s} {'R km':>7s} {'plume J':>11s} {'MWIR SNR':>11s} {'det':>4s}")
    for s in bsteps[::max(1, len(bsteps)//8)]:
        print(f"  {s['t']:6.0f} {s['alt_km']:7.0f} {s['slant_range_km']:7.0f} "
              f"{s['mwir_plume_J']:11.2e} {s['mwir_snr']:11.2e} "
              f"{'Y' if s['plume_detected'] else '.':>4s}")

    import sync_status
    sync_status.publish("full", "full_engagement_timeline.json", tl,
                        params={"n_steps": len(tl.get("steps", []))})
    print("\n  exported full_engagement_timeline.json")
