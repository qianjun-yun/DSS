"""
Geometry engine - relative geometry between DSS platform and ballistic target.

Aligns the target trajectory (M0) and the DSS orbit (M7) on a common time axis
(both in ECI), then computes per-time-step:
  - slant range  R_slant = |r_target - r_sat|
  - line-of-sight unit vector (sat -> target)
  - look angle from the satellite nadir
  - Earth-limb / horizon occultation test (is the target geometrically visible,
    i.e. not blocked by the Earth?)
  - Sun position (simple) for solar-illumination / eclipse bookkeeping downstream
  - relative range-rate (for the RRDI carrier-Doppler term, used later)

Earth-occultation test: the target is visible from the satellite if the line
segment between them does not pass below the Earth's surface. For two points
outside the Earth, the segment is blocked iff the closest approach of the
segment to Earth center is < R_E AND that closest point lies between them.

All SI, ECI frame.
"""

import numpy as np

R_E = 6378137.0
MU = 3.986004418e14
AU = 1.495978707e11


def earth_occulted(r_sat, r_tgt):
    """True if Earth blocks the LOS between satellite and target.
    Works on arrays of shape (N,3)."""
    r_sat = np.atleast_2d(r_sat)
    r_tgt = np.atleast_2d(r_tgt)
    d = r_tgt - r_sat
    L = np.linalg.norm(d, axis=1)
    dhat = d / L[:, None]
    # parameter s* of closest approach of the line to Earth center (origin)
    s_star = -np.sum(r_sat * dhat, axis=1)
    # clamp to the segment [0, L]
    s_clamped = np.clip(s_star, 0, L)
    closest = r_sat + s_clamped[:, None] * dhat
    d_center = np.linalg.norm(closest, axis=1)
    # occulted if closest approach within segment dips below surface
    blocked = (d_center < R_E) & (s_star > 0) & (s_star < L)
    return blocked


def look_angle_from_nadir(r_sat, r_tgt):
    """Angle (deg) between the satellite->target LOS and the satellite nadir
    (satellite->Earth-center) direction."""
    r_sat = np.atleast_2d(r_sat); r_tgt = np.atleast_2d(r_tgt)
    los = r_tgt - r_sat
    los = los / np.linalg.norm(los, axis=1)[:, None]
    nadir = -r_sat / np.linalg.norm(r_sat, axis=1)[:, None]
    cosang = np.sum(los * nadir, axis=1)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def sun_direction_eci(t_seconds, epoch_solar_lon=0.0):
    """Very simple Sun direction in ECI: Sun moves ~360 deg/year in the ecliptic.
    For engagement timescales (minutes) the Sun is effectively fixed; we place it
    in the ecliptic plane at a given solar longitude. Returns unit vector(s)."""
    obliquity = np.radians(23.44)
    lam = epoch_solar_lon + 0.0 * np.atleast_1d(t_seconds)  # fixed over minutes
    x = np.cos(lam)
    y = np.sin(lam) * np.cos(obliquity)
    z = np.sin(lam) * np.sin(obliquity)
    v = np.stack([x, y, z], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def in_eclipse(r_tgt, sun_hat):
    """True if the target is in Earth's shadow (cylindrical umbra approx).
    Target is eclipsed if it is on the anti-sun side AND its perpendicular
    distance from the Earth-Sun line is < R_E."""
    r_tgt = np.atleast_2d(r_tgt)
    sun_hat = np.atleast_2d(sun_hat)
    if sun_hat.shape[0] == 1:
        sun_hat = np.repeat(sun_hat, r_tgt.shape[0], axis=0)
    along = np.sum(r_tgt * sun_hat, axis=1)          # projection on sun direction
    perp = r_tgt - along[:, None] * sun_hat
    perp_d = np.linalg.norm(perp, axis=1)
    return (along < 0) & (perp_d < R_E)


def compute_geometry(traj, sat, t_grid=None, sun_solar_lon=0.0):
    """Align target trajectory and DSS orbit on a common time grid; compute
    relative geometry.

    traj   : output of trajectory.make_trajectory (target ECI states vs traj['t'])
    sat    : satellite_orbit.DSSPlatform
    t_grid : common time axis (s). Defaults to the trajectory time samples.
    """
    if t_grid is None:
        t_grid = traj["t"]
    # interpolate target ECI position onto t_grid
    tt = traj["t"]
    pos_t = np.zeros((t_grid.size, 3))
    vel_t = np.zeros((t_grid.size, 3))
    for k in range(3):
        pos_t[:, k] = np.interp(t_grid, tt, traj["pos_eci"][:, k])
        vel_t[:, k] = np.interp(t_grid, tt, traj["vel_eci"][:, k])
    # satellite states on t_grid
    pos_s, vel_s = sat.states(t_grid)

    d = pos_t - pos_s
    R_slant = np.linalg.norm(d, axis=1)
    los = d / R_slant[:, None]
    # relative range-rate
    v_rel = vel_t - vel_s
    range_rate = np.sum(v_rel * los, axis=1)

    look = look_angle_from_nadir(pos_s, pos_t)
    occ = earth_occulted(pos_s, pos_t)
    sun_hat = sun_direction_eci(t_grid, sun_solar_lon)
    ecl = in_eclipse(pos_t, sun_hat)
    visible = ~occ

    return {
        "t": t_grid,
        "pos_target": pos_t, "pos_sat": pos_s,
        "vel_target": vel_t, "vel_sat": vel_s,
        "R_slant": R_slant, "los": los, "range_rate": range_rate,
        "look_angle_deg": look, "occulted": occ, "visible": visible,
        "sun_hat": sun_hat, "eclipsed": ecl,
        "target_alt_km": (np.linalg.norm(pos_t, axis=1) - R_E) / 1e3,
    }


if __name__ == "__main__":
    import trajectory as tj
    import satellite_orbit as so

    traj = tj.make_trajectory((40, 100), (39, -77))
    # place a DSS satellite whose plane is near the engagement; tune RAAN/phase
    sat = so.DSSPlatform(altitude=1000e3, inclination_deg=81.0,
                         raan_deg=120.0, phase_deg=200.0)
    geo = compute_geometry(traj, sat)

    vis = geo["visible"]
    print(f"Engagement duration         = {geo['t'][-1]:.0f} s ({geo['t'][-1]/60:.1f} min)")
    print(f"Slant range min/max         = {geo['R_slant'].min()/1e3:.0f} / "
          f"{geo['R_slant'].max()/1e3:.0f} km")
    print(f"Look angle min/max          = {geo['look_angle_deg'].min():.1f} / "
          f"{geo['look_angle_deg'].max():.1f} deg")
    print(f"Visible fraction of flight  = {100*vis.mean():.0f}%")
    print(f"Eclipsed fraction of flight = {100*geo['eclipsed'].mean():.0f}%")
    print(f"Range-rate min/max          = {geo['range_rate'].min()/1e3:.2f} / "
          f"{geo['range_rate'].max()/1e3:.2f} km/s")
    if vis.any():
        idx = np.where(vis)[0]
        print(f"First visible at t = {geo['t'][idx[0]]:.0f} s, "
              f"last at t = {geo['t'][idx[-1]]:.0f} s")
        rmin_vis = geo["R_slant"][vis].min() / 1e3
        print(f"Closest visible slant range = {rmin_vis:.0f} km")
