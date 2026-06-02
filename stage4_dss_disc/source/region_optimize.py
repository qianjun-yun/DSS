"""
Ground-region coverage metrics + constellation optimization (M8 extension).

Given a ground region of interest (e.g. an ICBM deployment / launch area defined
by a lat/lon box), evaluate how well a Walker constellation provides PERSISTENT
coverage of that region: instantaneous satellites-in-view, revisit gaps, and
cumulative dwell. Then search the Walker parameter space (inclination, altitude,
t/p/f) to maximize region access continuity and dwell.

Coverage model: a satellite "covers" a ground point if the point is within the
satellite's sensor access cone, i.e. the satellite elevation angle above the
local horizon exceeds a minimum mask (default 10 deg). This is the standard
ground-access criterion (equivalently, the Earth-central angle to the subsatellite
point is below a max set by altitude and elevation mask).

Region metrics (averaged over a lat/lon grid of the region, over one analysis
window spanning at least one constellation ground-track repeat or a fixed dwell):
  - mean instantaneous N-in-view (dwell strength)
  - covered fraction of time (>=1 sat) per point -> region continuity
  - max revisit gap (longest interval with 0 sats) -> continuity stressor
  - mean number of sats >= 1 (persistence)

All SI, ECI frame; ground points rotate with Earth (sidereal rate).
"""

import numpy as np
import constellation as cn

R_E = cn.R_E
MU = cn.MU
OMEGA_E = 7.2921159e-5     # Earth rotation rate, rad/s


def latlon_to_eci(lat_deg, lon_deg, t, alt=0.0):
    """Ground point (rotating with Earth) position in ECI at time t.
    Simple model: ECI = R_z(OMEGA_E * t) applied to the t=0 ECEF position."""
    lat = np.radians(lat_deg); lon = np.radians(lon_deg)
    r = R_E + alt
    # ECEF at t=0
    x = r * np.cos(lat) * np.cos(lon)
    y = r * np.cos(lat) * np.sin(lon)
    z = r * np.sin(lat)
    th = OMEGA_E * t
    ct, st = np.cos(th), np.sin(th)
    return np.array([ct * x - st * y, st * x + ct * y, z])


def elevation_angle(sat_eci, ground_eci):
    """Elevation angle (deg) of the satellite above the ground point's local
    horizon."""
    up = ground_eci / np.linalg.norm(ground_eci)
    los = sat_eci - ground_eci
    rng = np.linalg.norm(los)
    if rng <= 0:
        return 90.0
    los_u = los / rng
    sin_el = np.dot(los_u, up)
    return np.degrees(np.arcsin(np.clip(sin_el, -1, 1)))


def region_grid(lat_range, lon_range, n_lat=3, n_lon=3):
    lats = np.linspace(lat_range[0], lat_range[1], n_lat)
    lons = np.linspace(lon_range[0], lon_range[1], n_lon)
    return [(la, lo) for la in lats for lo in lons]


def region_coverage(constellation, lat_range, lon_range,
                    window_s=None, dt_s=60.0, elev_mask_deg=10.0,
                    n_lat=3, n_lon=3):
    """Evaluate region coverage over an analysis window.

    window_s : analysis window (default = 1 orbital period; longer captures
               ground-track drift / revisit).
    Returns region-averaged continuity and dwell metrics.
    """
    if window_s is None:
        window_s = constellation.period()
    t_grid = np.arange(0, window_s, dt_s)
    pts = region_grid(lat_range, lon_range, n_lat, n_lon)
    pos_s, _ = constellation.states(t_grid)            # (n_sat, n_t, 3)
    n_sat = pos_s.shape[0]

    per_point = []
    for (la, lo) in pts:
        nview = np.zeros(t_grid.size, dtype=int)
        for k, t in enumerate(t_grid):
            g = latlon_to_eci(la, lo, t)
            cnt = 0
            for i in range(n_sat):
                if elevation_angle(pos_s[i, k], g) >= elev_mask_deg:
                    cnt += 1
            nview[k] = cnt
        covered = nview > 0
        # max revisit gap (consecutive uncovered steps)
        gap = 0; maxgap = 0
        for c in covered:
            gap = 0 if c else gap + 1
            maxgap = max(maxgap, gap)
        per_point.append({
            "lat": la, "lon": lo,
            "mean_nview": float(nview.mean()),
            "covered_frac": float(covered.mean()),
            "max_gap_min": maxgap * dt_s / 60.0,
        })
    mean_nview = np.mean([p["mean_nview"] for p in per_point])
    cov_frac = np.mean([p["covered_frac"] for p in per_point])
    worst_gap = np.max([p["max_gap_min"] for p in per_point])
    return {
        "mean_nview": float(mean_nview),
        "covered_fraction": float(cov_frac),
        "worst_revisit_gap_min": float(worst_gap),
        "per_point": per_point,
        "window_min": window_s / 60.0,
        "n_sat": n_sat,
    }


def coverage_score(metrics, w_cont=1.0, w_dwell=0.3, w_gap=0.02):
    """Scalar objective: reward continuity + dwell, penalize revisit gaps."""
    return (w_cont * metrics["covered_fraction"]
            + w_dwell * np.tanh(metrics["mean_nview"])
            - w_gap * metrics["worst_revisit_gap_min"] / 10.0)


def optimize_constellation(lat_range, lon_range, n_sat_budget=24,
                           inclinations=(53, 63, 70, 81, 87),
                           altitudes=(600e3, 800e3, 1000e3, 1200e3),
                           plane_options=(3, 4, 6),
                           f_options=(0, 1, 2),
                           elev_mask_deg=10.0, dt_s=120.0,
                           n_lat=3, n_lon=3):
    """Grid search over Walker parameters at a fixed satellite budget to
    maximize region coverage continuity + dwell. Returns ranked results."""
    results = []
    for inc in inclinations:
        for alt in altitudes:
            for p in plane_options:
                if n_sat_budget % p != 0:
                    continue
                for f in f_options:
                    if f >= p:
                        continue
                    con = cn.WalkerConstellation(altitude=alt, inclination_deg=inc,
                                                 t=n_sat_budget, p=p, f=f,
                                                 kind="delta")
                    m = region_coverage(con, lat_range, lon_range,
                                        elev_mask_deg=elev_mask_deg, dt_s=dt_s,
                                        n_lat=n_lat, n_lon=n_lon)
                    s = coverage_score(m)
                    results.append({
                        "inc": inc, "alt_km": alt/1e3, "p": p, "f": f,
                        "score": s, "covered_fraction": m["covered_fraction"],
                        "mean_nview": m["mean_nview"],
                        "worst_gap_min": m["worst_revisit_gap_min"],
                        "notation": con.notation(),
                    })
    results.sort(key=lambda r: -r["score"])
    return results


if __name__ == "__main__":
    # Example region: a mid-latitude deployment area (lat/lon box)
    lat_range = (40, 46)
    lon_range = (98, 108)
    print("Ground-region coverage optimization (M8 extension)\n")
    print(f"  region: lat {lat_range}, lon {lon_range} (deployment-area box)\n")

    # baseline
    base = cn.WalkerConstellation(altitude=1000e3, inclination_deg=81.0,
                                  t=24, p=4, f=1)
    m = region_coverage(base, lat_range, lon_range, dt_s=120.0)
    print(f"  baseline {base.notation()}:")
    print(f"    covered fraction = {m['covered_fraction']*100:.0f}%")
    print(f"    mean N in view   = {m['mean_nview']:.1f}")
    print(f"    worst revisit gap= {m['worst_revisit_gap_min']:.0f} min "
          f"(window {m['window_min']:.0f} min)\n")

    # optimize at 24-sat budget
    print("  optimizing Walker params at 24-sat budget (top 5):")
    res = optimize_constellation(lat_range, lon_range, n_sat_budget=24, dt_s=180.0)
    print(f"  {'rank':>4s} {'config':18s} {'inc':>4s} {'alt':>6s} {'cov':>5s} "
          f"{'Nview':>6s} {'gap min':>8s} {'score':>6s}")
    for r in res[:5]:
        print(f"  {res.index(r)+1:4d} {r['notation']:18s} {r['inc']:4.0f} "
              f"{r['alt_km']:5.0f}k {r['covered_fraction']*100:4.0f}% "
              f"{r['mean_nview']:6.1f} {r['worst_gap_min']:8.0f} {r['score']:6.2f}")
    best = res[0]
    print(f"\n  best for this region: {best['notation']} at {best['alt_km']:.0f} km")
    print(f"  ({best['covered_fraction']*100:.0f}% continuity, "
          f"mean {best['mean_nview']:.1f} in view, "
          f"worst gap {best['worst_gap_min']:.0f} min)")
