"""
M7 - Space-based sensor orbital motion (ECI frame).

Propagates a single DSS platform on a Keplerian orbit. Seeded with PWSA
Tracking-Layer anchors from the parameter survey: ~1000 km altitude, 81 deg
inclination, near-circular LEO.

Scope (Stage-4 slice 1): single satellite, two-body Keplerian propagation in
ECI. J2 NOT included (documented limitation). Constellation (M8) deferred.

Orbital elements used: a, e, i, RAAN (Omega), arg-perigee (omega), true-anomaly.
For a near-circular tracking orbit e~0, omega is ill-defined; we use a circular
orbit with an argument-of-latitude phase instead.

All SI, radians internally. Frame: ECI.
"""

import numpy as np

MU = 3.986004418e14
R_E = 6378137.0


def circular_orbit_state(altitude, inclination_deg, raan_deg, phase_deg, t):
    """State (pos, vel) in ECI for a circular orbit at given time(s) t (s).

    altitude       : m above R_E
    inclination_deg: orbital inclination
    raan_deg       : right ascension of ascending node
    phase_deg      : argument of latitude at t=0 (angle from ascending node)
    t              : scalar or array of times (s)
    """
    a = R_E + altitude
    n = np.sqrt(MU / a**3)                 # mean motion (rad/s)
    i = np.radians(inclination_deg)
    Om = np.radians(raan_deg)
    u0 = np.radians(phase_deg)

    t = np.atleast_1d(np.asarray(t, float))
    u = u0 + n * t                         # argument of latitude vs time
    v_circ = np.sqrt(MU / a)

    # position in orbital plane (perifocal-like, circular): along (cos u, sin u)
    # rotate by inclination and RAAN into ECI
    cosO, sinO = np.cos(Om), np.sin(Om)
    cosi, sini = np.cos(i), np.sin(i)

    pos = np.zeros((t.size, 3))
    vel = np.zeros((t.size, 3))
    for k in range(t.size):
        cu, su = np.cos(u[k]), np.sin(u[k])
        # position in plane
        x_p, y_p = a * cu, a * su
        # velocity in plane (circular)
        vx_p, vy_p = -v_circ * su, v_circ * cu
        # rotation: R_z(Om) R_x(i)
        def rot(xp, yp):
            # in-plane (xp,yp,0) -> apply R_x(i) then R_z(Om)
            x1 = xp
            y1 = yp * cosi
            z1 = yp * sini
            x = cosO * x1 - sinO * y1
            y = sinO * x1 + cosO * y1
            z = z1
            return np.array([x, y, z])
        pos[k] = rot(x_p, y_p)
        vel[k] = rot(vx_p, vy_p)
    return pos, vel


def orbital_period(altitude):
    a = R_E + altitude
    return 2 * np.pi * np.sqrt(a**3 / MU)


class DSSPlatform:
    """A single DSS satellite on a circular orbit, seeded with PWSA anchors."""
    def __init__(self, altitude=1000e3, inclination_deg=81.0,
                 raan_deg=0.0, phase_deg=0.0, name="DSS-1"):
        self.altitude = altitude
        self.inclination_deg = inclination_deg
        self.raan_deg = raan_deg
        self.phase_deg = phase_deg
        self.name = name

    def states(self, t):
        return circular_orbit_state(self.altitude, self.inclination_deg,
                                    self.raan_deg, self.phase_deg, t)

    def period(self):
        return orbital_period(self.altitude)

    def ground_speed(self):
        a = R_E + self.altitude
        return np.sqrt(MU / a)


def place_for_overpass(traj, altitude=1000e3, inclination_deg=81.0,
                       n_grid=73, name="DSS-1"):
    """Position a single DSS satellite so it passes near-overhead during the
    engagement. Scans RAAN x phase to minimize mid-flight slant range to the
    target. Returns a configured DSSPlatform.

    NOTE: this is an analysis convenience for the single-satellite slice; the
    full constellation module (M8) will instead place many satellites by Walker
    parameters and let coverage emerge. Documented as such.
    """
    t = traj["t"]
    mid_idx = t.size // 2
    t_mid = t[mid_idx]
    r_mid = traj["pos_eci"][mid_idx]
    best = None
    raans = np.linspace(0, 360, n_grid)
    phases = np.linspace(0, 360, n_grid)
    for raan in raans:
        for phase in phases:
            sat = DSSPlatform(altitude, inclination_deg, raan, phase, name)
            ps, _ = sat.states(np.array([t_mid]))
            d = np.linalg.norm(r_mid - ps[0])
            if best is None or d < best[0]:
                best = (d, raan, phase)
    return DSSPlatform(altitude, inclination_deg, best[1], best[2], name)


if __name__ == "__main__":
    sat = DSSPlatform()
    T = sat.period()
    print(f"DSS platform (PWSA-class anchors)")
    print(f"  altitude            = {sat.altitude/1e3:.0f} km")
    print(f"  inclination         = {sat.inclination_deg:.0f} deg")
    print(f"  orbital period      = {T:.0f} s ({T/60:.1f} min)")
    print(f"  orbital speed       = {sat.ground_speed()/1e3:.2f} km/s")

    # propagate one period, check radius constant and energy conserved
    t = np.linspace(0, T, 200)
    pos, vel = sat.states(t)
    r = np.linalg.norm(pos, axis=1)
    v = np.linalg.norm(vel, axis=1)
    energy = v**2 / 2 - MU / r
    h = np.linalg.norm(np.cross(pos, vel), axis=1)
    print(f"  radius variation    = {(r.max()-r.min())/r.mean():.2e} (circular -> ~0)")
    print(f"  energy drift        = {(energy.max()-energy.min())/abs(energy.mean()):.2e}")
    print(f"  ang.mom drift       = {(h.max()-h.min())/h.mean():.2e}")
    # check inclination: max latitude reached = inclination
    lat_max = np.degrees(np.arcsin(np.abs(pos[:,2]) / r).max())
    print(f"  max latitude reached= {lat_max:.1f} deg (should ~= inclination {sat.inclination_deg:.0f})")
