"""
End-to-end slice integration driver (Stage-4 slice 1).

Chains: M0 trajectory -> M7 DSS orbit -> geometry engine -> passive radiometry
(M5a) -> focal-plane PSF imaging -> single-object discrimination snapshot.
Exports a per-time-step timeline as JSON for the replayable dashboard.

Scope: single RV target, single DSS satellite, passive channel only. Boost
plume, decoy cloud, and RRDI channel are deferred to later thickening steps.
"""

import json
import numpy as np

import trajectory as tj
import satellite_orbit as so
import geometry_engine as ge
import thermal_model as thm
import passive_sensor as ps
import focal_plane as fp
from objects import canonical_RV


def run_slice(launch_latlon=(40, 100), target_latlon=(39, -77),
              sat_altitude=1000e3, sat_inclination=81.0,
              band="LWIR", lam=10e-6, aperture=0.30,
              n_traj=400, sun_solar_lon=30.0, seed=0, progress_cb=None):
    """Run the full slice; return a timeline dict ready for JSON export."""
    rng = np.random.default_rng(seed)

    # --- M0 target trajectory ---
    traj = tj.make_trajectory(launch_latlon, target_latlon, n_pts=n_traj)

    # --- M7 DSS satellite, placed for overpass ---
    sat = so.place_for_overpass(traj, altitude=sat_altitude,
                                inclination_deg=sat_inclination)

    # --- geometry on the trajectory time grid ---
    geo = ge.compute_geometry(traj, sat, sun_solar_lon=sun_solar_lon)

    # --- target object & its thermal state ---
    rv = canonical_RV()
    node = rv.thermal_node()
    T_eq = thm.equilibrium_temperature(node)

    # passive sensor params for this run
    p_passive = dict(ps.DEFAULT_PASSIVE)
    p_passive["band"] = band
    p_passive["D"] = aperture
    p_fpa = dict(fp.DEFAULT_FPA)
    p_fpa["lambda"] = lam
    p_fpa["D"] = aperture

    N = geo["t"].size
    steps = []
    for k in range(N):
        if progress_cb and (k % 25 == 0):
            progress_cb(100.0 * k / max(1, N), 'step ' + str(k))
        R = geo["R_slant"][k]
        vis = bool(geo["visible"][k])
        ecl = bool(geo["eclipsed"][k])
        # target temperature: in eclipse it would cool, but RV time constant is
        # hours -> over a ~36 min flight it stays near T_eq. Use T_eq (documented).
        T = T_eq
        # passive link budget at this slant range
        lb = ps.passive_link_budget(T, rv.eps, rv.area_proj_nominal, R,
                                    p=p_passive)
        snr = float(lb["SNR"][0]) if vis else 0.0
        detected = bool(vis and snr > p_passive.get("snr_threshold", 5.0)
                        if "snr_threshold" in p_passive else vis and snr > 5.0)

        # focal-plane centroid precision (only meaningful if detected)
        if detected:
            sigma_centroid = fp.centroid_precision(snr, lam, aperture)
            cross_range_m = sigma_centroid * R
        else:
            sigma_centroid = None
            cross_range_m = None

        # single-object discrimination snapshot: with one RV and passive-only,
        # the "discrimination" we can render is detection + thermal consistency
        # (does measured radiance imply an RV-class temperature?). This is the
        # passive custody/initial-classification function; full RV-vs-decoy
        # discrimination arrives when the decoy cloud + RRDI are added.
        classified_rv = bool(detected)  # single target, no decoy to confuse yet

        steps.append({
            "t": float(geo["t"][k]),
            "target_alt_km": float(geo["target_alt_km"][k]),
            "slant_range_km": float(R / 1e3),
            "look_angle_deg": float(geo["look_angle_deg"][k]),
            "range_rate_kms": float(geo["range_rate"][k] / 1e3),
            "visible": vis,
            "eclipsed": ecl,
            "snr": snr,
            "detected": detected,
            "centroid_sigma_urad": (float(sigma_centroid * 1e6)
                                    if sigma_centroid is not None else None),
            "cross_range_m": (float(cross_range_m)
                              if cross_range_m is not None else None),
            "classified_rv": classified_rv,
            # ECI positions for 3D/2D rendering (km)
            "pos_target_km": (geo["pos_target"][k] / 1e3).tolist(),
            "pos_sat_km": (geo["pos_sat"][k] / 1e3).tolist(),
        })

    # representative focal-plane images at three epochs (first-visible, closest,
    # last-visible) for the dashboard to display
    fpa_frames = {}
    vis_idx = np.where(geo["visible"])[0]
    if vis_idx.size:
        closest_idx = vis_idx[np.argmin(geo["R_slant"][vis_idx])]
        sample_epochs = {
            "first_visible": int(vis_idx[0]),
            "closest": int(closest_idx),
            "last_visible": int(vis_idx[-1]),
        }
        for label, idx in sample_epochs.items():
            R = geo["R_slant"][idx]
            lb = ps.passive_link_budget(T_eq, rv.eps, rv.area_proj_nominal, R,
                                        p=p_passive)
            snr = float(lb["SNR"][0])
            res = fp.image_point_target(signal_e=max(snr, 1) * 500, snr=snr,
                                        slant_range=R, phys_size=1.5, p=p_fpa,
                                        rng=np.random.default_rng(seed + idx))
            img = res["image"]
            # normalize for display
            img_disp = (img - img.min()) / (img.max() - img.min() + 1e-9)
            fpa_frames[label] = {
                "t": float(geo["t"][idx]),
                "slant_range_km": float(R / 1e3),
                "snr": snr,
                "resolved": bool(res["resolved"]),
                "image": img_disp.round(4).tolist(),
            }

    meta = {
        "launch_latlon": list(launch_latlon),
        "target_latlon": list(target_latlon),
        "range_km": float(traj["range_km"]),
        "apogee_km": float(traj["sol"]["apogee_alt"] / 1e3),
        "tof_s": float(traj["tof_s"]),
        "sat_altitude_km": sat_altitude / 1e3,
        "sat_inclination_deg": sat_inclination,
        "sat_raan_deg": sat.raan_deg,
        "sat_phase_deg": sat.phase_deg,
        "band": band, "lambda_um": lam * 1e6, "aperture_m": aperture,
        "diffraction_limit_urad": float(fp.airy_first_null(lam, aperture) * 1e6),
        "visible_fraction": float(geo["visible"].mean()),
        "n_steps": N,
    }
    return {"meta": meta, "steps": steps, "fpa_frames": fpa_frames}


if __name__ == "__main__":
    timeline = run_slice()
    m = timeline["meta"]
    print("END-TO-END SLICE RESULT")
    print(f"  engagement range      = {m['range_km']:.0f} km, apogee {m['apogee_km']:.0f} km")
    print(f"  time of flight        = {m['tof_s']:.0f} s ({m['tof_s']/60:.1f} min)")
    print(f"  DSS orbit             = {m['sat_altitude_km']:.0f} km / {m['sat_inclination_deg']:.0f} deg")
    print(f"  band / aperture       = {m['band']} {m['lambda_um']:.0f}um / {m['aperture_m']}m")
    print(f"  diffraction limit     = {m['diffraction_limit_urad']:.1f} urad")
    print(f"  visible fraction      = {100*m['visible_fraction']:.0f}%")
    print(f"  timeline steps        = {m['n_steps']}")
    det = [s for s in timeline["steps"] if s["detected"]]
    if det:
        snrs = [s["snr"] for s in det]
        crs = [s["cross_range_m"] for s in det if s["cross_range_m"]]
        print(f"  detected steps        = {len(det)} / {m['n_steps']}")
        print(f"  SNR over detection    = {min(snrs):.0f} - {max(snrs):.0f}")
        print(f"  cross-range precision = {min(crs):.2f} - {max(crs):.2f} m")
    print(f"  FPA sample frames     = {list(timeline['fpa_frames'].keys())}")

    # export JSON for dashboard
    import sync_status
    sync_status.publish("slice", "slice_timeline.json", timeline,
                        params={"n_steps": len(timeline.get("steps", []))})
    print("  exported slice_timeline.json")
