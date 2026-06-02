"""
M8 - Walker constellation generator + coverage/custody analysis (ECI).

Builds a Walker constellation from the standard i:t/p/f notation and provides
coverage analysis against an engagement trajectory: which satellites can see
the target at each time, the best (closest unoccluded) satellite, and custody
redundancy (how many satellites simultaneously hold the target).

Walker notation  i: t/p/f
  i = inclination (deg)
  t = total number of satellites
  p = number of equally-spaced orbital planes
  f = relative phasing parameter (integer 0..p-1), inter-plane phase offset
  s = t/p satellites per plane (must be integer)

Plane RAAN spacing:
  Delta (i:t/p/f):  RAAN_j = j * 360/p           (j = 0..p-1)     full 360 spread
  Star  (i:t/p/f):  RAAN_j = j * 180/p           (near-polar, 180 spread)
In-plane phasing of satellite k in plane j:
  u_jk = k * 360/s  +  f * j * 360/t             (argument of latitude at t=0)

Seeded with PWSA-class anchors (1000 km, 81 deg) but fully user-configurable.

All SI, ECI frame. This module is the authoritative physics; the interactive
dashboard mirrors this math in JS for live parameter adjustment.
"""

import numpy as np
import satellite_orbit as so
import geometry_engine as ge

MU = so.MU
R_E = so.R_E


class WalkerConstellation:
    """A Walker Delta or Star constellation of circular-orbit DSS platforms."""

    def __init__(self, altitude=1000e3, inclination_deg=81.0,
                 t=24, p=4, f=1, kind="delta", name="DSS-Walker"):
        assert t % p == 0, f"t ({t}) must be divisible by p ({p})"
        self.altitude = altitude
        self.inclination_deg = inclination_deg
        self.t = t
        self.p = p
        self.f = f % p if p > 0 else 0
        self.s = t // p                       # satellites per plane
        self.kind = kind                      # 'delta' or 'star'
        self.name = name
        self.sats = self._build()

    def _build(self):
        raan_span = 360.0 if self.kind == "delta" else 180.0
        sats = []
        for j in range(self.p):                       # plane index
            raan = j * raan_span / self.p
            for k in range(self.s):                   # sat index within plane
                u = (k * 360.0 / self.s
                     + self.f * j * 360.0 / self.t)
                sat = so.DSSPlatform(
                    altitude=self.altitude,
                    inclination_deg=self.inclination_deg,
                    raan_deg=raan % 360.0,
                    phase_deg=u % 360.0,
                    name=f"{self.name}-P{j}S{k}",
                )
                sat.plane = j
                sats.append(sat)
        return sats

    def notation(self):
        kind = "Delta" if self.kind == "delta" else "Star"
        return f"{kind} {self.inclination_deg:.0f}:{self.t}/{self.p}/{self.f}"

    def period(self):
        return so.orbital_period(self.altitude)

    def states(self, t):
        """All satellite states at time(s) t. Returns (n_sat, n_t, 3) arrays."""
        t = np.atleast_1d(np.asarray(t, float))
        pos = np.zeros((len(self.sats), t.size, 3))
        vel = np.zeros((len(self.sats), t.size, 3))
        for i, sat in enumerate(self.sats):
            ps, vs = sat.states(t)
            pos[i] = ps
            vel[i] = vs
        return pos, vel


def coverage_analysis(constellation, traj, t_grid=None,
                      max_range_km=None, max_look_deg=None):
    """Coverage of an engagement trajectory by the constellation.

    For each time step: which satellites see the target (not Earth-occulted,
    within optional max slant range and max look angle), the best satellite
    (min slant range among visible), and the custody count (number visible).

    traj         : trajectory dict with 't' and 'pos_eci'
    max_range_km : optional slant-range gate (e.g. RRDI range)
    max_look_deg : optional look-angle gate from nadir
    Returns dict with per-step arrays.
    """
    if t_grid is None:
        t_grid = traj["t"]
    # interpolate target onto t_grid
    tt = traj["t"]
    pos_t = np.zeros((t_grid.size, 3))
    for k in range(3):
        pos_t[:, k] = np.interp(t_grid, tt, traj["pos_eci"][:, k])

    pos_s, _ = constellation.states(t_grid)        # (n_sat, n_t, 3)
    n_sat = pos_s.shape[0]

    custody = np.zeros(t_grid.size, dtype=int)
    best_range = np.full(t_grid.size, np.inf)
    best_sat = np.full(t_grid.size, -1, dtype=int)
    visible_mask = np.zeros((n_sat, t_grid.size), dtype=bool)

    for i in range(n_sat):
        d = pos_t - pos_s[i]
        R = np.linalg.norm(d, axis=1)
        occ = ge.earth_occulted(pos_s[i], pos_t)
        vis = ~occ
        if max_range_km is not None:
            vis &= (R / 1e3 <= max_range_km)
        if max_look_deg is not None:
            look = ge.look_angle_from_nadir(pos_s[i], pos_t)
            vis &= (look <= max_look_deg)
        visible_mask[i] = vis
        custody += vis.astype(int)
        # update best (closest) visible satellite
        better = vis & (R < best_range)
        best_range[better] = R[better]
        best_sat[better] = i

    best_range_km = np.where(np.isfinite(best_range), best_range / 1e3, np.nan)
    return {
        "t": t_grid, "custody_count": custody,
        "best_sat": best_sat, "best_range_km": best_range_km,
        "visible_mask": visible_mask, "n_sat": n_sat,
        "covered_fraction": float((custody > 0).mean()),
        "mean_custody": float(custody.mean()),
        "max_custody": int(custody.max()),
        "gap_steps": int((custody == 0).sum()),
    }


if __name__ == "__main__":
    import trajectory as tj

    print("M8 Walker constellation + coverage analysis\n")
    # a representative constellation
    con = WalkerConstellation(altitude=1000e3, inclination_deg=81.0,
                              t=24, p=4, f=1, kind="delta")
    print(f"  notation        = {con.notation()}")
    print(f"  total sats      = {con.t} ({con.s} per plane x {con.p} planes)")
    print(f"  altitude        = {con.altitude/1e3:.0f} km")
    print(f"  orbital period  = {con.period()/60:.1f} min")

    # coverage of a representative engagement
    traj = tj.make_trajectory((40, 100), (39, -77))
    cov = coverage_analysis(con, traj)
    print(f"\n  coverage of engagement ({traj['range_km']:.0f} km, "
          f"{traj['tof_s']/60:.1f} min):")
    print(f"    covered fraction = {cov['covered_fraction']*100:.0f}%")
    print(f"    mean custody     = {cov['mean_custody']:.1f} sats")
    print(f"    max custody      = {cov['max_custody']} sats")
    print(f"    coverage gaps    = {cov['gap_steps']} / {len(cov['t'])} steps")

    # RRDI-range-gated coverage (who can actually discriminate)
    cov_rrdi = coverage_analysis(con, traj, max_range_km=2000)
    print(f"\n  RRDI-range (<2000 km) coverage:")
    print(f"    covered fraction = {cov_rrdi['covered_fraction']*100:.0f}%")
    print(f"    mean custody     = {cov_rrdi['mean_custody']:.1f} sats")

    # compare constellation sizes
    print(f"\n  coverage vs constellation size (full visibility):")
    for tt, pp in [(12, 3), (24, 4), (48, 6), (66, 6)]:
        c = WalkerConstellation(altitude=1000e3, inclination_deg=81.0,
                                t=tt, p=pp, f=1)
        cv = coverage_analysis(c, traj)
        print(f"    {c.notation():18s}: covered {cv['covered_fraction']*100:3.0f}%, "
              f"mean custody {cv['mean_custody']:.1f}")
