"""
M0 - Ballistic-missile trajectory generation (ECI frame).

Given launch and target latitude/longitude, compute the full ICBM trajectory:
  great-circle range/azimuth  ->  minimum-energy (or lofted/depressed) free-flight
  ellipse  ->  state (position, velocity) time history in Earth-Centered Inertial.

Physics anchors (from the parameter-foundation survey):
  - great-circle range/azimuth from spherical geodesy
  - Q-parameter free-flight ellipse (Bate-Mueller-White):
        Q = v^2 r / mu   (Q=1 circular, Q=2 escape)
        cos(Psi/2) form for range; min-energy burnout FPA Phi* = pi/4 - Psi/4
  - minimum-energy ICBM apogee ~ 1200 km; boost ~180-300 s; midcourse ~20-25 min
  - Earth: mu = 3.986004418e14 m^3/s^2, R_E = 6378.137 km, omega_E = 7.2921159e-5 rad/s

Scope of this module (Stage-4 slice 1):
  - single ballistic object (a unitary ICBM / single RV) on a non-rotating-Earth
    Keplerian free-flight arc. Boost is represented by a burnout state; midcourse
    is the analytic ellipse. Earth rotation is applied to convert launch/target
    geodetic positions into ECI at epoch (the free-flight arc itself is inertial).
  - J2 NOT included in this slice (documented limitation; <~1 km over 20 min).

All SI units, radians internally. Frame: ECI (geocentric inertial, z = spin axis).
"""

import numpy as np

# ---- Earth constants ----
MU = 3.986004418e14          # m^3/s^2
R_E = 6378137.0              # m (equatorial)
OMEGA_E = 7.2921159e-5       # rad/s
G0 = 9.80665


# ----------------------------------------------------------------------
# Geodesy
# ----------------------------------------------------------------------
def geodetic_to_ecef(lat, lon, alt=0.0):
    """Spherical-Earth geodetic (rad, rad, m) -> ECEF (m). Spherical approx."""
    r = R_E + alt
    x = r * np.cos(lat) * np.cos(lon)
    y = r * np.cos(lat) * np.sin(lon)
    z = r * np.sin(lat)
    return np.array([x, y, z])


def great_circle(lat1, lon1, lat2, lon2):
    """Central angle (rad) and initial azimuth (rad) from point1 to point2."""
    dlon = lon2 - lon1
    # central angle via haversine
    a = (np.sin((lat2 - lat1) / 2)**2
         + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2)
    central = 2 * np.arcsin(np.sqrt(a))
    # initial bearing
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    azimuth = np.arctan2(y, x)
    return central, azimuth


# ----------------------------------------------------------------------
# Free-flight ellipse (Q-parameter formulation, Bate-Mueller-White)
# ----------------------------------------------------------------------
def minimum_energy_solution(Psi, r_bo=None):
    """Minimum-energy free-flight for ground-range central angle Psi.
    Returns dict with burnout speed v_bo, flight-path angle phi_bo, Q_bo,
    apogee altitude, and time of flight. Assumes burnout radius r_bo (default
    R_E + 200 km) and symmetric trajectory (launch alt = impact alt = surface).
    """
    if r_bo is None:
        r_bo = R_E + 200e3
    # minimum-energy optimum burnout flight-path angle
    phi_bo = np.pi / 4 - Psi / 4
    # For minimum energy, solve Q_bo from the range equation:
    #   cos(Psi/2) = (1 - Q cos^2 phi) / sqrt(1 + Q(Q-2)cos^2 phi)
    # At minimum energy there is a closed relation; solve numerically for Q.
    cphi2 = np.cos(phi_bo)**2
    target = np.cos(Psi / 2)

    def range_residual(Q):
        denom = np.sqrt(1 + Q * (Q - 2) * cphi2)
        return (1 - Q * cphi2) / denom - target

    # bisection for Q in (0, 2)
    lo, hi = 1e-4, 1.9999
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if range_residual(lo) * range_residual(mid) <= 0:
            hi = mid
        else:
            lo = mid
    Q_bo = 0.5 * (lo + hi)

    v_bo = np.sqrt(Q_bo * MU / r_bo)
    # orbital elements of the free-flight ellipse
    energy = v_bo**2 / 2 - MU / r_bo
    a = -MU / (2 * energy)                      # semi-major axis
    h = r_bo * v_bo * np.cos(phi_bo)            # specific ang. momentum
    e = np.sqrt(1 + 2 * energy * h**2 / MU**2)  # eccentricity
    r_apogee = a * (1 + e)
    apogee_alt = r_apogee - R_E
    return {
        "Psi": Psi, "phi_bo": phi_bo, "Q_bo": Q_bo, "v_bo": v_bo,
        "r_bo": r_bo, "a": a, "e": e, "h": h, "energy": energy,
        "r_apogee": r_apogee, "apogee_alt": apogee_alt,
    }


def time_of_flight(sol):
    """Free-flight time between burnout and reentry (symmetric) via Kepler's eqn.
    Burnout and reentry are at the same radius r_bo, symmetric about apogee.
    """
    a, e, r_bo = sol["a"], sol["e"], sol["r_bo"]
    # true anomaly at burnout: r = a(1-e^2)/(1+e cos nu)
    cos_nu = (a * (1 - e**2) / r_bo - 1) / e
    cos_nu = np.clip(cos_nu, -1, 1)
    nu_bo = np.arccos(cos_nu)            # take the ascending (pre-apogee) root
    # but burnout is BEFORE apogee so true anomaly is negative side; we want the
    # arc from burnout (nu = -nu_bo... ) up over apogee to reentry (+...).
    # eccentric anomaly
    E_bo = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu_bo / 2))
    M_bo = E_bo - e * np.sin(E_bo)       # mean anomaly at burnout-symmetric point
    n = np.sqrt(MU / sol["a"]**3)        # mean motion
    # time from burnout to apogee is (pi - M_bo)/n ; total free flight = 2x
    t_bo_to_apogee = (np.pi - M_bo) / n
    return 2 * t_bo_to_apogee


def propagate_freeflight(sol, n_pts=400):
    """Propagate the free-flight ellipse in the ORBIT PLANE (perifocal-like 2D),
    returning arrays of (t, r, nu, x_plane, y_plane, vx_plane, vy_plane).
    The arc runs from burnout, over apogee, to symmetric reentry.
    """
    a, e, r_bo = sol["a"], sol["e"], sol["r_bo"]
    cos_nu = np.clip((a * (1 - e**2) / r_bo - 1) / e, -1, 1)
    nu_bo = np.arccos(cos_nu)
    # arc: nu from -(pi - small)... actually from -nu_start over 0(perigee side?)
    # Simpler: sweep true anomaly from nu_bo_entry to 2pi - nu_bo_entry through pi.
    # Burnout occurs on the ascending branch at true anomaly nu1 = nu_bo measured
    # from perigee; apogee at pi; reentry at 2pi - nu_bo.
    nu1 = nu_bo
    nu2 = 2 * np.pi - nu_bo
    nus = np.linspace(nu1, nu2, n_pts)

    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nus))
    x = r * np.cos(nus)
    y = r * np.sin(nus)
    # velocity in perifocal frame
    vfac = np.sqrt(MU / p)
    vx = -vfac * np.sin(nus)
    vy = vfac * (e + np.cos(nus))

    # time from burnout via Kepler's equation at each nu
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nus / 2),
                       np.sqrt(1 + e) * np.cos(nus / 2))
    M = E - e * np.sin(E)
    n = np.sqrt(MU / a**3)
    t = (M - M[0]) / n
    t = t - t[0]
    return {"t": t, "r": r, "nu": nus,
            "x_plane": x, "y_plane": y, "vx_plane": vx, "vy_plane": vy}


# ----------------------------------------------------------------------
# Assemble full ECI trajectory
# ----------------------------------------------------------------------
def orbit_plane_to_eci(traj2d, launch_ecef, target_ecef):
    """Rotate the in-plane (perifocal) trajectory into ECI so that it starts at
    the launch site and the orbit plane contains launch & target directions.

    We build an orthonormal basis:
      e1 = unit(launch position)              (perigee-side reference)
      n  = unit(launch x target)              (orbit-plane normal)
      e2 = n x e1
    The 2D (x_plane, y_plane) are expressed with perigee along +x of the
    perifocal frame; we align the burnout point (first sample) with the launch
    direction by an in-plane rotation.
    """
    L = launch_ecef / np.linalg.norm(launch_ecef)
    T = target_ecef / np.linalg.norm(target_ecef)
    nrm = np.cross(L, T)
    if np.linalg.norm(nrm) < 1e-9:
        nrm = np.array([0, 0, 1.0])
    nrm = nrm / np.linalg.norm(nrm)
    e1 = L
    e2 = np.cross(nrm, e1)

    # in-plane angle of the first sample (burnout), measured from perifocal +x
    x0, y0 = traj2d["x_plane"][0], traj2d["y_plane"][0]
    ang0 = np.arctan2(y0, x0)

    # rotate each in-plane point so that the burnout direction maps to e1, and
    # increasing along-track maps toward target (e2 direction).
    pos_eci = np.zeros((traj2d["t"].size, 3))
    vel_eci = np.zeros((traj2d["t"].size, 3))
    for i in range(traj2d["t"].size):
        xi, yi = traj2d["x_plane"][i], traj2d["y_plane"][i]
        ri = np.hypot(xi, yi)
        ang = np.arctan2(yi, xi) - ang0          # angle relative to burnout
        pos_eci[i] = ri * (np.cos(ang) * e1 + np.sin(ang) * e2)
        # velocity rotate likewise
        vxi, vyi = traj2d["vx_plane"][i], traj2d["vy_plane"][i]
        # rotate velocity vector by (-ang0) about plane normal then express in basis
        vang = np.arctan2(vyi, vxi) - ang0
        vmag = np.hypot(vxi, vyi)
        vel_eci[i] = vmag * (np.cos(vang) * e1 + np.sin(vang) * e2)
    return pos_eci, vel_eci


def make_trajectory(launch_latlon, target_latlon, r_bo_alt=200e3, n_pts=400):
    """Top-level: lat/lon (deg) of launch & target -> ECI trajectory dict."""
    lat1, lon1 = np.radians(launch_latlon)
    lat2, lon2 = np.radians(target_latlon)
    Psi, az = great_circle(lat1, lon1, lat2, lon2)
    sol = minimum_energy_solution(Psi, r_bo=R_E + r_bo_alt)
    tof = time_of_flight(sol)
    traj2d = propagate_freeflight(sol, n_pts=n_pts)

    launch_ecef = geodetic_to_ecef(lat1, lon1)
    target_ecef = geodetic_to_ecef(lat2, lon2)
    pos_eci, vel_eci = orbit_plane_to_eci(traj2d, launch_ecef, target_ecef)

    return {
        "Psi_deg": np.degrees(Psi), "azimuth_deg": np.degrees(az),
        "range_km": Psi * R_E / 1e3,
        "sol": sol, "tof_s": tof,
        "t": traj2d["t"], "pos_eci": pos_eci, "vel_eci": vel_eci,
        "alt_km": (np.linalg.norm(pos_eci, axis=1) - R_E) / 1e3,
        "launch_ecef": launch_ecef, "target_ecef": target_ecef,
    }


if __name__ == "__main__":
    # Example: a ~9000 km ICBM engagement
    launch = (40.0, 100.0)     # deg lat, lon
    target = (39.0, -77.0)     # deg lat, lon (~Washington DC longitude)
    traj = make_trajectory(launch, target)
    s = traj["sol"]
    print(f"Great-circle range      = {traj['range_km']:.0f} km "
          f"(central angle {traj['Psi_deg']:.1f} deg)")
    print(f"Launch azimuth          = {traj['azimuth_deg']:.1f} deg")
    print(f"Burnout speed v_bo      = {s['v_bo']:.0f} m/s ({s['v_bo']/1e3:.2f} km/s)")
    print(f"Burnout FPA phi_bo      = {np.degrees(s['phi_bo']):.1f} deg")
    print(f"Q_bo                    = {s['Q_bo']:.3f}")
    print(f"Eccentricity e          = {s['e']:.4f}")
    print(f"Apogee altitude         = {s['apogee_alt']/1e3:.0f} km")
    print(f"Time of flight          = {traj['tof_s']:.0f} s ({traj['tof_s']/60:.1f} min)")
    print(f"Max altitude (sampled)  = {traj['alt_km'].max():.0f} km")
    print(f"Trajectory samples      = {traj['t'].size}")
