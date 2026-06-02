"""
Cueing-chain integrated cluster slice (Stage-4 thickening step 2 integration).

Extends run_cluster_slice by running the RRDI cueing chain at each (subsampled)
engagement step where the cluster is deployed and visible: passive detection ->
candidate list -> per-object RRDI inertia inversion -> fused classification.

Produces an enriched timeline that, in addition to passive detection/blob data,
carries per-object RRDI classification (which object is declared the RV) and a
running correctness score. Exported as cluster_rrdi_timeline.json for an
upgraded dashboard.

To keep runtime bounded (attitude solves are the cost driver), the RRDI chain is
evaluated on a coarse time grid (every Nth visible step); passive geometry is
still computed on the full grid.
"""

import json
import numpy as np

import trajectory as tj
import satellite_orbit as so
import geometry_engine as ge
import thermal_model as thm
import passive_sensor as ps
import release_dynamics as rel
import focal_plane as fp
import cluster as cl
import two_color as tc
import rrdi_cueing as rc
from run_cluster_slice import count_blobs


def run_cluster_rrdi(launch_latlon=(40, 100), target_latlon=(39, -77),
                     sat_altitude=1000e3, sat_inclination=81.0,
                     lam=10e-6, aperture=0.30, band="LWIR",
                     n_traj=180, rrdi_every=6, sun_solar_lon=30.0, seed=0,
                     adaptive=False, coarse_dt=20.0, fine_dt=1.0,
                     rrdi_dwell_s=30.0, progress_cb=None):
    traj = tj.make_trajectory(launch_latlon, target_latlon, n_pts=max(n_traj, 600) if adaptive else n_traj)
    sat = so.place_for_overpass(traj, altitude=sat_altitude,
                                inclination_deg=sat_inclination)
    dep = cl.deploy_cluster(traj)
    objs = dep["objects"]
    nobj = len(objs)

    p_passive = dict(ps.DEFAULT_PASSIVE); p_passive["band"] = band; p_passive["D"] = aperture
    p_active = dict(__import__("active_sensor").DEFAULT_ACTIVE)
    dl = fp.airy_first_null(lam, aperture)

    # time grid + satellite states + per-object positions.
    # adaptive=True: coarse stepping, fine (fine_dt) only inside RRDI (R^-4)
    # detection windows; the expensive cueing chain runs ONLY on in-window steps.
    if adaptive:
        import adaptive_step as ad
        win = ad.make_adaptive_rrdi_windows(traj, sat, objs, p_active,
                                            coarse_dt=coarse_dt, fine_dt=fine_dt)
        t = win["t"]
        in_window = win["in_window"]
        pos_sat, vel_sat = sat.states(t)
        obj_pos_grid = [ad.interp_positions(traj["t"], o["pos_eci"], t) for o in objs]
        adaptive_meta = {"n_coarse": win["n_coarse"], "n_adaptive": win["n_adaptive"],
                         "n_windows": win["n_windows"], "coarse_dt": coarse_dt,
                         "fine_dt": fine_dt}
    else:
        t = traj["t"]
        in_window = None
        pos_sat, vel_sat = sat.states(t)
        obj_pos_grid = [o["pos_eci"] for o in objs]
        adaptive_meta = None

    obj_geo = []
    for oi, o in enumerate(objs):
        opos = obj_pos_grid[oi]
        d = opos - pos_sat
        R = np.linalg.norm(d, axis=1)
        los = d / R[:, None]
        occ = ge.earth_occulted(pos_sat, opos)
        T_eq = thm.equilibrium_temperature(o["obj"].thermal_node())
        rr = np.gradient(R, t)
        obj_geo.append({"R": R, "los": los, "occ": occ, "T_eq": T_eq,
                        "range_rate": rr, "pos": opos,
                        "obj": o["obj"], "name": o["name"]})

    # RV reference for passive thermal consistency + inertia band
    rv = objs[0]["obj"]
    rv_R21, rv_Teq, _ = tc.feat_D7_two_color(rv)
    rv_ref = {"Teq": rv_Teq, "R21": rv_R21, "inertia": rv.inertia[0]}

    # persistent post-deployment tumbling state per object (set ONCE at
    # separation, evolves deterministically -- not re-drawn each look).
    import attitude_dynamics as _att
    rng_w = np.random.default_rng(seed + 999)
    w0_list = []
    for g in obj_geo:
        dL = rel.sample_dL_population(1, rc.DEFAULT_CUEING["assumed_impulse"],
                                      rc.DEFAULT_CUEING["assumed_tipoff_sigma"],
                                      rng=rng_w)[0]
        w0_list.append(_att.angular_momentum_from_impulse(g["obj"].inertia, dL))

    steps = []
    rrdi_eval_count = 0
    _last_cue_t = [-1e9]   # last engagement time the cueing chain ran (cadence gate)
    correct_cum = 0
    rrdi_inrange_count = 0
    rrdi_inrange_correct = 0
    for k in range(t.size):
        if progress_cb and (k % 25 == 0):
            progress_cb(100.0 * k / max(1, t.size), 'step ' + str(k))
        deployed = bool(t[k] >= dep["t_deploy"])
        # passive per-object detection + focal-plane angles
        rv_los = obj_geo[0]["los"][k]
        tmp = np.array([0, 0, 1.0])
        ea = np.cross(rv_los, tmp); na = np.linalg.norm(ea)
        ea = ea/na if na > 1e-9 else np.array([1.0, 0, 0])
        eb = np.cross(rv_los, ea)

        per_obj = []
        for g in obj_geo:
            R = g["R"][k]; los = g["los"][k]; vis = not bool(g["occ"][k])
            ax = float(np.dot(los, ea)); ay = float(np.dot(los, eb))
            if vis:
                lb = ps.passive_link_budget(g["T_eq"], g["obj"].eps,
                                            g["obj"].area_proj_nominal, R, p=p_passive)
                snr = float(lb["SNR"][0])
            else:
                snr = 0.0
            det = bool(vis and snr > 5.0)
            per_obj.append({"name": g["name"], "R_km": float(R/1e3), "snr": snr,
                            "detected": det, "visible": vis,
                            "ax_urad": ax*1e6, "ay_urad": ay*1e6})

        detected_objs = [po for po in per_obj if po["detected"]]
        n_det = len(detected_objs)
        n_blobs = count_blobs(detected_objs, dl*1e6)

        # ---- RRDI cueing chain ----
        # adaptive: run only inside RRDI detection windows (fine steps).
        # legacy: fixed every-Nth-step subsampling.
        rrdi_block = None
        if in_window is not None:
            # adaptive: 1 s timeline for smooth display, but the EXPENSIVE cueing
            # chain (attitude solve) runs only on a bounded cadence within the
            # window (every ~rrdi_dwell_s of engagement time), not every 1 s.
            in_win = bool(deployed and n_det > 0 and in_window[k])
            due = (t[k] - _last_cue_t[0]) >= rrdi_dwell_s
            do_rrdi = bool(in_win and due)
            if do_rrdi:
                _last_cue_t[0] = t[k]
        else:
            do_rrdi = (deployed and n_det > 0 and (k % rrdi_every == 0))
        if do_rrdi:
            geo_per_obj = [{"R": g["R"][k], "los": g["los"][k],
                            "range_rate": float(g["range_rate"][k]),
                            "detected": per_obj[i]["detected"]}
                           for i, g in enumerate(obj_geo)]
            out = rc.run_cueing_chain([g["obj"] for g in obj_geo], geo_per_obj,
                                      rv_ref, p_active=p_active, seed=seed + k,
                                      w0_list=w0_list)
            declared = [r["idx"] for r in out["results"] if r["classify"]["declared_rv"]]
            correct = bool(declared == [0])
            # was the RV within RRDI detection range this step? (active channel
            # produced a detection for the true RV)
            rv_result = next((r for r in out["results"] if r["idx"] == 0), None)
            rv_rrdi_detectable = bool(rv_result and rv_result["meas"]["detectable"])
            rrdi_eval_count += 1
            correct_cum += int(correct)
            if rv_rrdi_detectable:
                rrdi_inrange_count += 1
                rrdi_inrange_correct += int(correct)
            rrdi_block = {
                "declared_rv_idx": declared,
                "correct": correct,
                "rv_rrdi_detectable": rv_rrdi_detectable,
                "dwell_total_s": out["dwell_total_s"],
                "per_object": [
                    {"idx": r["idx"], "name": r["meas"]["name"],
                     "tumble_rpm": r["meas"]["tumble_rpm"],
                     "I_inferred": r["meas"]["I_inferred"],
                     "I_true": r["meas"]["I_true_perp"],
                     "rrdi_detectable": r["meas"]["detectable"],
                     "active_rv": r["classify"]["active_rv"],
                     "passive_rv": r["classify"]["passive_rv"],
                     "declared_rv": r["classify"]["declared_rv"],
                     "is_true_rv": r["is_true_rv"]}
                    for r in out["results"]
                ],
            }

        steps.append({
            "t": float(t[k]), "deployed": deployed,
            "rv_alt_km": float((np.linalg.norm(obj_geo[0]["pos"][k]) - ge.R_E)/1e3),
            "rv_range_km": float(obj_geo[0]["R"][k]/1e3),
            "any_visible": bool(any(po["visible"] for po in per_obj)),
            "n_detected": n_det, "n_blobs": n_blobs,
            "objects": per_obj,
            "rrdi": rrdi_block,
            "pos_sat_km": (pos_sat[k]/1e3).tolist(),
            "cluster_pos_km": [(g["pos"][k]/1e3).tolist() for g in obj_geo],
        })

    meta = {
        "launch_latlon": list(launch_latlon), "target_latlon": list(target_latlon),
        "range_km": float(traj["range_km"]), "apogee_km": float(traj["sol"]["apogee_alt"]/1e3),
        "tof_s": float(traj["tof_s"]), "sat_altitude_km": sat_altitude/1e3,
        "sat_inclination_deg": sat_inclination, "band": band,
        "lambda_um": lam*1e6, "aperture_m": aperture,
        "diffraction_limit_urad": float(dl*1e6),
        "n_objects": nobj, "t_deploy_s": float(dep["t_deploy"]),
        "object_names": [o["name"] for o in objs],
        "object_dv_ms": [float(o["dv_mag"]) for o in objs],
        "rv_band_inertia": float(rc.rv_consistency_band_inertia_from_ref(rv_ref, rc.DEFAULT_CUEING)),
        "n_steps": t.size, "rrdi_every": rrdi_every, "adaptive": adaptive_meta,
        "rrdi_evals": rrdi_eval_count,
        "rrdi_correct": correct_cum,
        "rrdi_accuracy": float(correct_cum/rrdi_eval_count) if rrdi_eval_count else None,
        "rrdi_inrange_evals": rrdi_inrange_count,
        "rrdi_inrange_correct": rrdi_inrange_correct,
        "rrdi_inrange_accuracy": (float(rrdi_inrange_correct/rrdi_inrange_count)
                                  if rrdi_inrange_count else None),
    }
    return {"meta": meta, "steps": steps}


if __name__ == "__main__":
    tl = run_cluster_rrdi(adaptive=True)
    m = tl["meta"]
    print("CLUSTER + RRDI CUEING CHAIN RESULT\n")
    print(f"  cluster            = {m['n_objects']} objects: {', '.join(n.replace('Canonical ','').replace('Tier-','T') for n in m['object_names'])}")
    print(f"  RV inertia band    = {m['rv_band_inertia']:.2f} kg.m^2")
    print(f"  RRDI evaluations   = {m['rrdi_evals']} (every {m['rrdi_every']} steps)")
    print(f"  RRDI overall acc   = {m['rrdi_accuracy']:.0%} (all steps, incl. out-of-range)")
    if m['rrdi_inrange_accuracy'] is not None:
        print(f"  RRDI in-range acc  = {m['rrdi_inrange_accuracy']:.0%} "
              f"({m['rrdi_inrange_evals']} steps within RRDI detection range)")
    print(f"  -> RRDI is a TERMINAL-CONFIRMATION sensor (R^-4 link): it can only")
    print(f"     classify within its short detection window near closest approach.\n")
    # show a representative RRDI snapshot near closest approach
    rrdi_steps = [s for s in tl["steps"] if s["rrdi"]]
    if rrdi_steps:
        mid = rrdi_steps[len(rrdi_steps)//2]
        print(f"  representative snapshot at t={mid['t']:.0f}s "
              f"(RV range {mid['rv_range_km']:.0f} km):")
        print(f"  {'object':24s} {'tumble':>7s} {'I_inf':>7s} {'act':>4s} {'pas':>4s} {'RV?':>4s} truth")
        for po in mid["rrdi"]["per_object"]:
            print(f"  {po['name'].replace('Canonical ','').replace('Tier-','T'):24s} "
                  f"{po['tumble_rpm']:6.2f}r {po['I_inferred']:7.3f} "
                  f"{'Y' if po['active_rv'] else '.':>4s} "
                  f"{'Y' if po['passive_rv'] else '.':>4s} "
                  f"{'RV' if po['declared_rv'] else 'dec':>4s} "
                  f"{'RV' if po['is_true_rv'] else 'decoy'}")
        print(f"  -> declared RV indices: {mid['rrdi']['declared_rv_idx']}, "
              f"correct={mid['rrdi']['correct']}")

    import sync_status
    sync_status.publish("rrdi", "cluster_rrdi_timeline.json", tl,
                        params={"n_steps": len(tl.get("steps", []))})
    print("\n  exported cluster_rrdi_timeline.json")
