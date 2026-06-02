"""
VV&A for the boost-phase trajectory + plume model.

VVA-B1  state continuity at burnout (boost end = free-flight start)
VVA-B2  boost kinematics sane: altitude monotonic, speed monotonic 0->v_bo,
        boost duration in survey range, average acceleration plausible
VVA-B3  plume MWIR dominance: plume >> hardbody in MWIR; ratio falls with altitude
VVA-B4  plume intensity magnitudes within survey-anchored order of magnitude
VVA-B5  band crossover: hardbody relatively brighter in LWIR than in MWIR
"""

import numpy as np
import boost_trajectory as bt
import plume_model as pm


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_b1_continuity():
    banner("VVA-B1  state continuity at burnout")
    full = bt.make_full_trajectory((40, 100), (39, -77))
    b = full["boost"]; fr = full["free"]
    dpos = np.linalg.norm(b["pos_eci"][-1] - fr["pos_eci"][0])
    dvel = np.linalg.norm(b["vel_eci"][-1] - fr["vel_eci"][0])
    print(f"  position mismatch = {dpos:.3e} m  [{'PASS' if dpos<1e-3 else 'FAIL'}]")
    print(f"  velocity mismatch = {dvel:.3e} m/s [{'PASS' if dvel<1e-3 else 'FAIL'}]")
    return dpos < 1e-3 and dvel < 1e-3


def vva_b2_kinematics():
    banner("VVA-B2  boost kinematics sanity")
    full = bt.make_full_trajectory((40, 100), (39, -77), T_boost=200.0)
    b = full["boost"]
    alt_mono = np.all(np.diff(b["alt_km"]) >= -1e-6)
    speed = np.linalg.norm(b["vel_eci"], axis=1)
    speed_mono = np.all(np.diff(speed) >= -1e-6)
    dur_ok = 180 <= b["T_boost"] <= 300
    avg_accel = b["v_bo_mag"] / b["T_boost"]   # m/s^2
    accel_g = avg_accel / 9.80665
    print(f"  altitude monotonic rising = {alt_mono}  [{'PASS' if alt_mono else 'FAIL'}]")
    print(f"  speed monotonic 0->v_bo   = {speed_mono}  [{'PASS' if speed_mono else 'FAIL'}]")
    print(f"  boost duration {b['T_boost']:.0f}s in [180,300] = {dur_ok}  [{'PASS' if dur_ok else 'FAIL'}]")
    print(f"  avg acceleration = {avg_accel:.1f} m/s^2 ({accel_g:.1f} g) "
          f"[{'PASS' if 1 < accel_g < 10 else 'CHECK'}]")
    return alt_mono and speed_mono and dur_ok


def vva_b3_mwir_dominance():
    banner("VVA-B3  plume MWIR dominance & altitude falloff")
    lo = pm.boost_signature(10, "MWIR")
    hi = pm.boost_signature(100, "MWIR")
    dom_lo = lo["plume_hardbody_ratio"] > 100
    dom_hi = hi["plume_hardbody_ratio"] > 100
    falls = lo["J_plume"] > hi["J_plume"]
    print(f"  low-alt  MWIR plume/hardbody = {lo['plume_hardbody_ratio']:.0f}  "
          f"[{'PASS' if dom_lo else 'FAIL'}]")
    print(f"  high-alt MWIR plume/hardbody = {hi['plume_hardbody_ratio']:.0f}  "
          f"[{'PASS' if dom_hi else 'FAIL'}]")
    print(f"  plume intensity falls with altitude = {falls}  [{'PASS' if falls else 'FAIL'}]")
    return dom_lo and dom_hi and falls


def vva_b4_magnitudes():
    banner("VVA-B4  plume intensity magnitude vs survey anchors")
    # survey: peak afterburning ~1-10 MW/sr-um band; integrated MWIR band (2um wide)
    # should be ~ MW/sr scale at low altitude; intrinsic core hundreds-thousands kW/sr
    lo = pm.plume_intensity(10, "MWIR")
    hi = pm.plume_intensity(100, "MWIR")
    lo_ok = 1e5 < lo < 1e8     # ~0.1-100 MW/sr band-integrated
    hi_ok = 1e4 < hi < 1e7
    print(f"  low-alt MWIR plume J  = {lo:.3e} W/sr  [{'PASS' if lo_ok else 'CHECK'}]")
    print(f"  high-alt MWIR plume J = {hi:.3e} W/sr  [{'PASS' if hi_ok else 'CHECK'}]")
    print(f"  (survey: peak ~MW/sr scale, intrinsic core hundreds-thousands kW/sr)")
    return lo_ok and hi_ok


def vva_b5_band_crossover():
    banner("VVA-B5  hardbody relatively brighter in LWIR than MWIR")
    mw = pm.boost_signature(50, "MWIR")
    lw = pm.boost_signature(50, "LWIR")
    # hardbody fraction of total should be larger in LWIR
    frac_mw = mw["J_hardbody"] / mw["J_total"]
    frac_lw = lw["J_hardbody"] / lw["J_total"]
    ok = frac_lw > frac_mw
    print(f"  hardbody fraction in MWIR = {frac_mw:.2e}")
    print(f"  hardbody fraction in LWIR = {frac_lw:.2e}")
    print(f"  hardbody relatively brighter in LWIR = {ok}  [{'PASS' if ok else 'FAIL'}]")
    return ok


if __name__ == "__main__":
    results = {
        "VVA-B1": vva_b1_continuity(),
        "VVA-B2": vva_b2_kinematics(),
        "VVA-B3": vva_b3_mwir_dominance(),
        "VVA-B4": vva_b4_magnitudes(),
        "VVA-B5": vva_b5_band_crossover(),
    }
    banner("BOOST + PLUME VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
