"""
Cluster slice driver (Stage-4 thickening step 1 integration).

Extends run_slice to a CLUSTER: deploys RV + decoys, computes per-object
geometry vs the DSS satellite, renders the cluster as multiple PSFs on the focal
plane, and reports per-object detection plus the resolve/blend (data-association)
state of the cluster as a whole.

Exports cluster_timeline.json for the dashboard.
"""

import json
import numpy as np

import trajectory as tj
import satellite_orbit as so
import geometry_engine as ge
import thermal_model as thm
import passive_sensor as ps
import focal_plane as fp
import cluster as cl
import two_color as tc


# --- two-color band definitions (m) ---
_MW = (3e-6, 5e-6)
_LW = (8e-6, 12e-6)


def _band_emissivities(obj):
    """Per-band emissivity (MWIR, LWIR) for an object, via two_color spectral
    classes; falls back to the broadband eps if no spectral class."""
    sc = getattr(obj, "spectral_class", None)
    if sc and sc in tc.SPECTRAL_EPS:
        d = tc.SPECTRAL_EPS[sc]
        return d["eps_MW"], d["eps_LW"]
    if obj.eps <= 0.15:
        d = tc.SPECTRAL_EPS["aluminized"]; return d["eps_MW"], d["eps_LW"]
    if getattr(obj, "kind", "") == "RV":
        d = tc.SPECTRAL_EPS["RV"]; return d["eps_MW"], d["eps_LW"]
    return obj.eps, obj.eps


def _two_color_radiance(T, eps_mw, eps_lw, area):
    """Relative two-band radiant intensity (W/sr-ish, arbitrary common scale)
    J = eps * M_band(T) * area / pi. Used for relative focal-plane brightness."""
    M_mw = thm.planck_band_exitance(np.array([T]), *_MW)[0]
    M_lw = thm.planck_band_exitance(np.array([T]), *_LW)[0]
    J_mw = eps_mw * M_mw * area / np.pi
    J_lw = eps_lw * M_lw * area / np.pi
    return float(J_mw), float(J_lw)


# precompute a temperature->color-ratio table for inversion (graybody ref)
_T_TABLE = np.linspace(150.0, 500.0, 351)
_RATIO_TABLE = np.array([
    thm.planck_band_exitance(np.array([T]), *_MW)[0]
    / thm.planck_band_exitance(np.array([T]), *_LW)[0]
    for T in _T_TABLE
])


def _invert_temperature(J_mw, J_lw, eps_mw, eps_lw):
    """Recover apparent temperature from the measured two-band ratio, correcting
    for the (assumed-known) emissivity ratio. Demonstration-grade, not a
    radiometric calibration. Returns NaN if inputs are degenerate."""
    if J_lw <= 0 or J_mw <= 0:
        return float("nan")
    meas_ratio = (J_mw / J_lw)
    # remove emissivity ratio to get the graybody color ratio
    if eps_mw <= 0 or eps_lw <= 0:
        return float("nan")
    gray_ratio = meas_ratio * (eps_lw / eps_mw)
    # invert via the monotonic table
    if gray_ratio <= _RATIO_TABLE[0]:
        return float(_T_TABLE[0])
    if gray_ratio >= _RATIO_TABLE[-1]:
        return float(_T_TABLE[-1])
    idx = np.searchsorted(_RATIO_TABLE, gray_ratio)
    # linear interpolate
    r0, r1 = _RATIO_TABLE[idx-1], _RATIO_TABLE[idx]
    t0, t1 = _T_TABLE[idx-1], _T_TABLE[idx]
    frac = (gray_ratio - r0) / (r1 - r0) if r1 > r0 else 0.0
    return float(t0 + frac * (t1 - t0))


def run_cluster_slice(launch_latlon=(40, 100), target_latlon=(39, -77),
                      sat_altitude=1000e3, sat_inclination=81.0,
                      lam=10e-6, aperture=0.30, band="LWIR",
                      n_traj=300, sun_solar_lon=30.0, seed=0,
                      adaptive=False, coarse_dt=20.0, fine_dt=1.0, progress_cb=None):
    traj = tj.make_trajectory(launch_latlon, target_latlon, n_pts=n_traj)
    sat = so.place_for_overpass(traj, altitude=sat_altitude,
                                inclination_deg=sat_inclination)
    dep = cl.deploy_cluster(traj)
    objs = dep["objects"]
    nobj = len(objs)

    p_passive = dict(ps.DEFAULT_PASSIVE); p_passive["band"] = band; p_passive["D"] = aperture
    p_fpa = dict(fp.DEFAULT_FPA); p_fpa["lambda"] = lam; p_fpa["D"] = aperture
    dl = fp.airy_first_null(lam, aperture)        # diffraction limit (rad)

    # time grid + per-object positions + satellite states.
    # adaptive=False: uniform traj grid (legacy). adaptive=True: coarse stepping
    # with 1 s (fine_dt) refinement inside detection windows (enhancement step 2).
    if adaptive:
        import adaptive_step as ad
        eng = ad.make_adaptive_engagement(
            launch_latlon=launch_latlon, target_latlon=target_latlon,
            sat_altitude=sat_altitude, sat_inclination=sat_inclination,
            band=band, aperture=aperture,
            coarse_dt=coarse_dt, fine_dt=fine_dt, base_pts=max(600, n_traj))
        t = eng["t"]
        pos_sat, vel_sat = eng["pos_sat"], eng["vel_sat"]
        obj_pos_grid = eng["obj_pos"]        # list of (Nt,3) per object
        adaptive_meta = {"n_coarse": eng["n_coarse"], "n_adaptive": eng["n_adaptive"],
                         "n_windows": len(eng["runs"]), "coarse_dt": coarse_dt,
                         "fine_dt": fine_dt}
    else:
        t = traj["t"]
        pos_sat, vel_sat = sat.states(t)
        obj_pos_grid = [o["pos_eci"] for o in objs]
        adaptive_meta = None

    # per-object geometry + thermal
    obj_geo = []
    for oi, o in enumerate(objs):
        opos = obj_pos_grid[oi]               # positions on the (adaptive) grid
        d = opos - pos_sat
        R = np.linalg.norm(d, axis=1)
        los = d / R[:, None]
        occ = ge.earth_occulted(pos_sat, opos)
        T_eq = thm.equilibrium_temperature(o["obj"].thermal_node())
        eps_mw, eps_lw = _band_emissivities(o["obj"])
        obj_geo.append({"R": R, "los": los, "occ": occ, "T_eq": T_eq,
                        "eps_mw": eps_mw, "eps_lw": eps_lw,
                        "area": o["obj"].area_proj_nominal,
                        "pos": opos,
                        "obj": o["obj"], "name": o["name"]})

    steps = []
    for k in range(t.size):
        if progress_cb and (k % 25 == 0):
            progress_cb(100.0 * k / max(1, t.size), 'step ' + str(k))
        # reference LOS = RV LOS; compute each object's angular offset from it
        rv_los = obj_geo[0]["los"][k]
        # build a small-angle tangent basis around rv_los
        tmp = np.array([0, 0, 1.0])
        ea = np.cross(rv_los, tmp); na = np.linalg.norm(ea)
        ea = ea/na if na > 1e-9 else np.array([1.0, 0, 0])
        eb = np.cross(rv_los, ea)

        per_obj = []
        sources_ang = []
        sources_I = []
        for g in obj_geo:
            R = g["R"][k]; los = g["los"][k]; vis = not bool(g["occ"][k])
            # angular offset of this object's LOS from RV LOS (rad)
            ax = float(np.dot(los, ea)); ay = float(np.dot(los, eb))
            # radiometric SNR
            if vis:
                lb = ps.passive_link_budget(g["T_eq"], g["obj"].eps,
                                            g["obj"].area_proj_nominal, R, p=p_passive)
                snr = float(lb["SNR"][0])
            else:
                snr = 0.0
            det = bool(vis and snr > 5.0)
            # two-color radiances (relative) + inferred apparent temperature
            if vis:
                J_mw, J_lw = _two_color_radiance(g["T_eq"], g["eps_mw"],
                                                 g["eps_lw"], g["area"])
                # attenuate by 1/R^2 for relative focal-plane brightness
                inv_r2 = 1.0 / (R / 1e6) ** 2     # scale so numbers are O(1) at ~1000km
                J_mw_obs = J_mw * inv_r2
                J_lw_obs = J_lw * inv_r2
                T_inf = _invert_temperature(J_mw_obs, J_lw_obs,
                                            g["eps_mw"], g["eps_lw"])
            else:
                J_mw_obs = J_lw_obs = 0.0
                T_inf = float("nan")
            per_obj.append({"name": g["name"], "R_km": float(R/1e3),
                            "snr": snr, "detected": det, "visible": vis,
                            "ax_urad": ax*1e6, "ay_urad": ay*1e6,
                            "T_eq": float(g["T_eq"]),
                            "J_mw": float(J_mw_obs), "J_lw": float(J_lw_obs),
                            "T_infer": (None if (T_inf != T_inf) else float(T_inf))})
            if det:
                sources_ang.append((ax, ay))
                sources_I.append(max(snr, 1.0))

        # cluster resolve/blend: count resolvable objects = those whose nearest
        # neighbor (among detected) is separated by > diffraction limit
        detected_objs = [po for po in per_obj if po["detected"]]
        n_det = len(detected_objs)
        n_resolved_pairs = 0
        min_sep_urad = None
        if n_det >= 2:
            angs = np.array([[po["ax_urad"], po["ay_urad"]] for po in detected_objs])
            seps = []
            for i in range(n_det):
                for j in range(i+1, n_det):
                    s = np.hypot(*(angs[i]-angs[j]))
                    seps.append(s)
            min_sep_urad = float(min(seps))
        # how many distinct blobs would the FPA show? objects within dl of a
        # brighter neighbor merge. Approximate: count objects whose angular
        # separation from ALL others exceeds dl, plus merged groups.
        n_blobs = count_blobs(detected_objs, dl*1e6)

        steps.append({
            "t": float(t[k]),
            "deployed": bool(t[k] >= dep["t_deploy"]),
            "rv_alt_km": float((np.linalg.norm(obj_geo[0]["pos"][k]) - ge.R_E)/1e3),
            "rv_range_km": float(obj_geo[0]["R"][k]/1e3),
            "any_visible": bool(any(po["visible"] for po in per_obj)),
            "n_detected": n_det,
            "n_blobs": n_blobs,
            "min_sep_urad": min_sep_urad,
            "objects": per_obj,
            "pos_sat_km": (pos_sat[k]/1e3).tolist(),
            "cluster_pos_km": [(g["pos"][k]/1e3).tolist() for g in obj_geo],
        })

    # FPA frames at three epochs: just-deployed, mid, closest
    rv_R = obj_geo[0]["R"]
    vis_mask = ~obj_geo[0]["occ"]
    fpa_frames = {}
    if vis_mask.any():
        vis_idx = np.where(vis_mask)[0]
        closest_idx = int(vis_idx[np.argmin(rv_R[vis_idx])])
        early_idx = int(vis_idx[0])
        mid_idx = int(vis_idx[len(vis_idx)//2])
        for label, idx in [("early", early_idx), ("mid", mid_idx), ("closest", closest_idx)]:
            st = steps[idx]
            srcs = []; Is = []
            for po in st["objects"]:
                if po["detected"]:
                    srcs.append((po["ax_urad"]/1e6, po["ay_urad"]/1e6))
                    Is.append(max(po["snr"], 1.0)*300)
            if not srcs:
                continue
            # recenter sources on their mean so the cluster sits in the cutout
            mx = np.mean([s[0] for s in srcs]); my = np.mean([s[1] for s in srcs])
            srcs = [(s[0]-mx, s[1]-my) for s in srcs]
            img, axis = fp.focal_plane_image(srcs, Is, p=p_fpa, noise=True,
                                             rng=np.random.default_rng(seed+idx))
            img = np.clip(img, 0, None)
            img_disp = (img - img.min())/(img.max()-img.min()+1e-9)
            fpa_frames[label] = {
                "t": float(t[idx]),
                "rv_range_km": float(rv_R[idx]/1e3),
                "n_detected": st["n_detected"],
                "n_blobs": st["n_blobs"],
                "min_sep_urad": st["min_sep_urad"],
                "image": img_disp.round(4).tolist(),
            }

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
        "n_steps": t.size,
        "adaptive": adaptive_meta,
    }
    return {"meta": meta, "steps": steps, "fpa_frames": fpa_frames}


def count_blobs(detected_objs, dl_urad):
    """Count distinct focal-plane blobs: union-find objects whose angular
    separation is below the diffraction limit (they merge into one blob)."""
    n = len(detected_objs)
    if n == 0:
        return 0
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        parent[find(a)] = find(b)
    angs = [(po["ax_urad"], po["ay_urad"]) for po in detected_objs]
    for i in range(n):
        for j in range(i+1, n):
            if np.hypot(angs[i][0]-angs[j][0], angs[i][1]-angs[j][1]) < dl_urad:
                union(i, j)
    return len({find(i) for i in range(n)})


if __name__ == "__main__":
    tl = run_cluster_slice(adaptive=True)
    m = tl["meta"]
    print("CLUSTER SLICE RESULT")
    print(f"  cluster              = {m['n_objects']} objects: {', '.join(m['object_names'])}")
    print(f"  deploy at            = {m['t_deploy_s']:.0f} s")
    print(f"  diffraction limit    = {m['diffraction_limit_urad']:.1f} urad")
    print(f"  separation dV (m/s)  = {[round(x,2) for x in m['object_dv_ms']]}")
    # blob count over time
    print("\n  resolve/blend over flight (RV visible window):")
    vis_steps = [s for s in tl["steps"] if s["any_visible"] and s["deployed"]]
    for frac in [0.0, 0.33, 0.66, 1.0]:
        if not vis_steps: break
        s = vis_steps[int(frac*(len(vis_steps)-1))]
        ms = f"{s['min_sep_urad']:.1f}" if s['min_sep_urad'] else "n/a"
        print(f"    t={s['t']:5.0f}s: detected={s['n_detected']} blobs={s['n_blobs']} "
              f"min_sep={ms} urad (limit {m['diffraction_limit_urad']:.0f})")
    print(f"\n  FPA frames           = {list(tl['fpa_frames'].keys())}")
    for k, fr in tl["fpa_frames"].items():
        ms = f"{fr['min_sep_urad']:.1f}" if fr['min_sep_urad'] else "n/a"
        print(f"    {k:8s}: R={fr['rv_range_km']:.0f}km detected={fr['n_detected']} "
              f"blobs={fr['n_blobs']} min_sep={ms}urad")

    import sync_status
    r = sync_status.publish(
        "cluster", "cluster_timeline.json", tl,
        params={"adaptive": (m["adaptive"] is not None),
                "n_steps": m["n_steps"],
                "coarse_dt": (m["adaptive"] or {}).get("coarse_dt"),
                "fine_dt": (m["adaptive"] or {}).get("fine_dt")})
    print(f"\n  exported cluster_timeline.json (atomic) + status.json "
          f"[{r['n_steps']} steps]")
