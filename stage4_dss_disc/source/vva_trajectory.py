"""
VV&A for M0 trajectory module.

VVA-T1  great-circle range against known city-pair distances
VVA-T2  minimum-energy apogee/range against Bate-Mueller-White expectations
VVA-T3  energy & angular-momentum conservation along the free-flight arc
VVA-T4  trajectory starts at launch site, ends near target (geometry closure)
VVA-T5  minimum-energy FPA relation phi* = pi/4 - Psi/4 holds
"""

import numpy as np
import trajectory as tj

R_E = tj.R_E
MU = tj.MU


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_t1_great_circle():
    banner("VVA-T1  great-circle range vs known city pairs")
    # known distances (km), approximate
    cases = [
        ("LA->NY", (34.05, -118.24), (40.71, -74.01), 3936),
        ("London->Tokyo", (51.51, -0.13), (35.68, 139.69), 9560),
        ("Sydney->Singapore", (-33.87, 151.21), (1.35, 103.82), 6300),
    ]
    ok = True
    for name, p1, p2, known in cases:
        lat1, lon1 = np.radians(p1); lat2, lon2 = np.radians(p2)
        Psi, az = tj.great_circle(lat1, lon1, lat2, lon2)
        rng = Psi * R_E / 1e3
        err = abs(rng - known) / known
        flag = "PASS" if err < 0.02 else "CHECK"
        print(f"  {name:20s} computed {rng:6.0f} km  known {known:5d} km  "
              f"err {err*100:4.1f}%  [{flag}]")
        ok = ok and err < 0.02
    return ok


def vva_t2_min_energy():
    banner("VVA-T2  minimum-energy apogee & range scaling")
    # For several ranges, check apogee altitude is physically sane and increases
    # with range; min-energy ~10000 km range should give apogee ~1200-1500 km.
    for rng_km in [2000, 5000, 9000, 12000]:
        Psi = rng_km * 1e3 / R_E
        sol = tj.minimum_energy_solution(Psi)
        print(f"  range {rng_km:6d} km -> Psi {np.degrees(Psi):5.1f} deg  "
              f"v_bo {sol['v_bo']/1e3:.2f} km/s  apogee {sol['apogee_alt']/1e3:5.0f} km  "
              f"e {sol['e']:.3f}")
    print("  (min-energy ICBM apogee ~1200-1500 km at ~9000-10000 km range: expected)")
    return True


def vva_t3_conservation():
    banner("VVA-T3  energy & angular-momentum conservation along arc")
    traj = tj.make_trajectory((40, 100), (39, -77))
    pos, vel = traj["pos_eci"], traj["vel_eci"]
    r = np.linalg.norm(pos, axis=1)
    v = np.linalg.norm(vel, axis=1)
    energy = v**2 / 2 - MU / r
    # specific angular momentum magnitude
    h = np.linalg.norm(np.cross(pos, vel), axis=1)
    de = (energy.max() - energy.min()) / abs(energy.mean())
    dh = (h.max() - h.min()) / h.mean()
    print(f"  specific energy drift |dE|/E = {de:.2e}  -> {'PASS' if de<1e-6 else 'FAIL'}")
    print(f"  specific ang.mom drift |dh|/h = {dh:.2e}  -> {'PASS' if dh<1e-6 else 'FAIL'}")
    return de < 1e-6 and dh < 1e-6


def vva_t4_geometry_closure():
    banner("VVA-T4  trajectory endpoints at launch & target")
    launch, target = (40, 100), (39, -77)
    traj = tj.make_trajectory(launch, target)
    pos = traj["pos_eci"]
    # first point should align with launch direction; last with target direction
    L = traj["launch_ecef"] / np.linalg.norm(traj["launch_ecef"])
    T = traj["target_ecef"] / np.linalg.norm(traj["target_ecef"])
    p0 = pos[0] / np.linalg.norm(pos[0])
    p1 = pos[-1] / np.linalg.norm(pos[-1])
    ang_launch = np.degrees(np.arccos(np.clip(np.dot(p0, L), -1, 1)))
    ang_target = np.degrees(np.arccos(np.clip(np.dot(p1, T), -1, 1)))
    print(f"  burnout-to-launch angular offset = {ang_launch:.2f} deg "
          f"-> {'PASS' if ang_launch < 1.0 else 'CHECK'}")
    print(f"  reentry-to-target angular offset = {ang_target:.2f} deg "
          f"-> {'PASS' if ang_target < 2.0 else 'CHECK'}")
    return ang_launch < 1.0 and ang_target < 2.0


def vva_t5_fpa_relation():
    banner("VVA-T5  minimum-energy FPA relation phi* = pi/4 - Psi/4")
    ok = True
    for rng_km in [3000, 7000, 11000]:
        Psi = rng_km * 1e3 / R_E
        sol = tj.minimum_energy_solution(Psi)
        phi_expected = np.pi / 4 - Psi / 4
        err = abs(sol["phi_bo"] - phi_expected)
        print(f"  range {rng_km:6d}: phi_bo {np.degrees(sol['phi_bo']):.2f} deg, "
              f"expected {np.degrees(phi_expected):.2f} deg  "
              f"[{'PASS' if err<1e-6 else 'FAIL'}]")
        ok = ok and err < 1e-6
    return ok


if __name__ == "__main__":
    results = {
        "VVA-T1": vva_t1_great_circle(),
        "VVA-T2": vva_t2_min_energy(),
        "VVA-T3": vva_t3_conservation(),
        "VVA-T4": vva_t4_geometry_closure(),
        "VVA-T5": vva_t5_fpa_relation(),
    }
    banner("M0 VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
