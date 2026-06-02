"""
VV&A for M8 Walker constellation.

VVA-W1  all satellites at correct altitude & inclination (max latitude = i)
VVA-W2  plane RAAN spacing correct (360/p delta, 180/p star)
VVA-W3  per-plane in-plane phasing + inter-plane phase offset correct
VVA-W4  each satellite orbit conserves energy/ang.mom (circular)
VVA-W5  coverage monotonic in constellation size (more sats -> >= custody)
VVA-W6  t not divisible by p raises (config guard)
"""

import numpy as np
import constellation as cn
import satellite_orbit as so

R_E = cn.R_E
MU = cn.MU


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_w1_altitude_inclination():
    banner("VVA-W1  altitude & inclination of all satellites")
    con = cn.WalkerConstellation(altitude=1000e3, inclination_deg=81.0,
                                 t=24, p=4, f=1)
    T = con.period()
    t = np.linspace(0, T, 60)
    pos, _ = con.states(t)
    ok = True
    for i in range(pos.shape[0]):
        r = np.linalg.norm(pos[i], axis=1)
        alt = (r.mean() - R_E) / 1e3
        max_lat = np.degrees(np.arcsin(np.clip(np.abs(pos[i][:, 2]) / r, 0, 1)).max())
        alt_ok = abs(alt - 1000) < 1.0
        inc_ok = abs(max_lat - 81.0) < 1.0
        ok = ok and alt_ok and inc_ok
    print(f"  all {pos.shape[0]} sats at 1000 km alt & 81 deg inclination: "
          f"[{'PASS' if ok else 'FAIL'}]")
    return ok


def vva_w2_raan_spacing():
    banner("VVA-W2  plane RAAN spacing")
    # delta: 360/p
    con = cn.WalkerConstellation(t=24, p=4, f=1, kind="delta")
    raans = sorted({round(s.raan_deg, 3) for s in con.sats})
    expected = [j * 360.0 / 4 for j in range(4)]
    delta_ok = np.allclose(raans, expected, atol=1e-6)
    print(f"  delta RAANs = {raans}, expected {expected} [{'PASS' if delta_ok else 'FAIL'}]")
    # star: 180/p
    con_s = cn.WalkerConstellation(t=24, p=4, f=1, kind="star")
    raans_s = sorted({round(s.raan_deg, 3) for s in con_s.sats})
    expected_s = [j * 180.0 / 4 for j in range(4)]
    star_ok = np.allclose(raans_s, expected_s, atol=1e-6)
    print(f"  star  RAANs = {raans_s}, expected {expected_s} [{'PASS' if star_ok else 'FAIL'}]")
    return delta_ok and star_ok


def vva_w3_phasing():
    banner("VVA-W3  in-plane + inter-plane phasing")
    t, p, f = 24, 4, 1
    con = cn.WalkerConstellation(t=t, p=p, f=f, kind="delta")
    s = t // p
    ok = True
    for sat in con.sats:
        j = sat.plane
        # recover k from name
        k = int(sat.name.split("S")[-1])
        expected_u = (k * 360.0 / s + f * j * 360.0 / t) % 360.0
        if abs((sat.phase_deg - expected_u + 180) % 360 - 180) > 1e-6:
            ok = False
    print(f"  in-plane spacing 360/s + inter-plane offset f*j*360/t: "
          f"[{'PASS' if ok else 'FAIL'}]")
    return ok


def vva_w4_orbit_conservation():
    banner("VVA-W4  per-satellite orbit conservation (circular)")
    con = cn.WalkerConstellation(t=12, p=3, f=1)
    T = con.period()
    t = np.linspace(0, T, 100)
    pos, vel = con.states(t)
    worst_e = 0; worst_h = 0
    for i in range(pos.shape[0]):
        r = np.linalg.norm(pos[i], axis=1); v = np.linalg.norm(vel[i], axis=1)
        energy = v**2/2 - MU/r
        h = np.linalg.norm(np.cross(pos[i], vel[i]), axis=1)
        worst_e = max(worst_e, (energy.max()-energy.min())/abs(energy.mean()))
        worst_h = max(worst_h, (h.max()-h.min())/h.mean())
    print(f"  worst energy drift = {worst_e:.2e} [{'PASS' if worst_e<1e-9 else 'FAIL'}]")
    print(f"  worst ang.mom drift= {worst_h:.2e} [{'PASS' if worst_h<1e-9 else 'FAIL'}]")
    return worst_e < 1e-9 and worst_h < 1e-9


def vva_w5_coverage_monotonic():
    banner("VVA-W5  coverage monotonic in constellation size")
    import trajectory as tj
    traj = tj.make_trajectory((40, 100), (39, -77))
    sizes = [(12, 3), (24, 4), (48, 6)]
    mean_cust = []
    for tt, pp in sizes:
        c = cn.WalkerConstellation(t=tt, p=pp, f=1)
        cv = cn.coverage_analysis(c, traj)
        mean_cust.append(cv["mean_custody"])
    mono = all(mean_cust[i] <= mean_cust[i+1] for i in range(len(mean_cust)-1))
    print(f"  mean custody by size {[f'{m:.1f}' for m in mean_cust]} "
          f"non-decreasing: [{'PASS' if mono else 'FAIL'}]")
    return mono


def vva_w6_config_guard():
    banner("VVA-W6  config guard (t not divisible by p)")
    try:
        cn.WalkerConstellation(t=25, p=4, f=1)
        print("  no error raised [FAIL]")
        return False
    except AssertionError:
        print("  AssertionError raised for t=25,p=4 [PASS]")
        return True


if __name__ == "__main__":
    results = {
        "VVA-W1": vva_w1_altitude_inclination(),
        "VVA-W2": vva_w2_raan_spacing(),
        "VVA-W3": vva_w3_phasing(),
        "VVA-W4": vva_w4_orbit_conservation(),
        "VVA-W5": vva_w5_coverage_monotonic(),
        "VVA-W6": vva_w6_config_guard(),
    }
    banner("M8 WALKER CONSTELLATION VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
