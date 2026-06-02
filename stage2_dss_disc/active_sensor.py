"""
M5b - Active RRDI (Range-Resolved Doppler Imaging) sensor channel (DSS-class).

Core physics:
  1. Coherent (heterodyne) link budget for a monostatic LADAR
     -- transmitter aperture D, range R, target diffuse reflectance rho
     -- shot-noise-limited SNR: SNR = (eta * P_r * T_int) / (h*nu)
        for FMCW / continuous coherent integration over T_int
  2. Range resolution from signal bandwidth: dR = c / (2B)
  3. Cross-range (Doppler) resolution from coherent integration time
     dv = lambda / (2 T_int) ; cross-range = dv * R / |w_perp|
  4. Effective coherent integration window is BOUNDED by the target's
     rotation: a body point at radius r contributes a Doppler spread of
     4*pi*|w_perp|*r/lambda Hz. To keep Doppler bins meaningful we need
     T_int <~ 1 / (target Doppler bandwidth) ; we adopt the formulation
        T_int_max = lambda / (4 * |w_perp| * L_body)
     where L_body is the target half-length perpendicular to spin axis.
  5. Micro-Doppler signature: simulate the body as a set of scattering
     centers, project their inertial velocities onto LOS, accumulate
     Doppler spectrum. Used to ESTIMATE the tumbling rate w_perp and,
     combined with the imparted dL prior, INFER moment-of-inertia indicator.

Speckle: per FID-002, we model coherent speckle as fully developed (single-
realization SNR penalty of 1) and report a CONSERVATIVE image quality. This
GIVES A LOWER BOUND on discrimination capability rather than an optimistic one.

Reference parameters are GENERIC for a coherent LADAR payload; not any
specific fielded system. All SI units.
"""

import numpy as np
import thermal_model as thm  # (unused but kept for symmetry / future band cross-checks)
from attitude_dynamics import quat_to_rotmat


# ---- generic active RRDI sensor parameters (canonical, not fielded) ----
# These are GENERIC representatives of a large-platform space-based coherent
# LADAR sized for ~kW-class transmit power and ~1 m aperture, consistent with
# the order-of-magnitude DSS analysis. NOT any specific fielded system.
DEFAULT_ACTIVE = {
    "lam":      1.55e-6,       # laser wavelength, m (Er-doped fiber band)
    "D":        1.0,           # aperture, m (Tx = Rx)
    "P_tx":     500.0,         # average transmit power, W
    "tau_opt":  0.5,           # one-way optical throughput (applied 2x = round-trip)
    "eta_q":    0.85,          # detector quantum efficiency
    "rho":      0.10,          # target diffuse reflectance at lambda
    "B_signal": 150e6,         # signal bandwidth for range resolution, Hz (-> 1m)
    "T_int":    1.0e-3,        # requested coherent integration time; capped by rotation
    "speckle_penalty": 1.0,    # 1 = fully developed speckle (worst-case, conservative)
    "snr_threshold": 10.0,     # minimum SNR for "image-quality" detection
}

C_LIGHT = 2.99792458e8
H_PLANCK = 6.62607015e-34


# ----------------------------------------------------------------------
# Coherent link budget
# ----------------------------------------------------------------------
def beam_footprint_area(D, lam, R):
    """Diffraction-limited Gaussian beam footprint area at range R.
    Use w_R = 1.22 * lam * R / D (Airy first-null radius)."""
    w_R = 1.22 * lam * R / D
    return np.pi * w_R**2


def rrdi_link_budget(A_target_proj, R, p=None):
    """Monostatic coherent LADAR link budget.

    Returns received power, shot-noise-limited SNR and image-quality flag.

    Diffuse target (Lambertian) model:
      P_target_intercepted = P_tx * A_target / A_beam
      Backscatter intensity (W/sr) = rho * P_target_intercepted / pi
      P_r at receiver = (rho * P_target_intercepted / pi) * (A_rx / R^2)
    Round-trip optical loss = tau_opt^2.

    Shot-noise-limited coherent SNR (per coherent integration window T_int):
        SNR = eta_q * P_r * T_int / (h * nu) * speckle_penalty
    """
    if p is None:
        p = DEFAULT_ACTIVE
    A_beam = beam_footprint_area(p["D"], p["lam"], R)
    A_rx = np.pi * (p["D"] / 2.0) ** 2
    P_intercept = p["P_tx"] * (A_target_proj / A_beam) * p["tau_opt"]
    I_back = p["rho"] * P_intercept / np.pi               # W/sr (Lambertian)
    P_r = I_back * (A_rx / R**2) * p["tau_opt"]            # second tau_opt for receive

    nu = C_LIGHT / p["lam"]
    photon_energy = H_PLANCK * nu
    SNR = (p["eta_q"] * P_r * p["T_int"] / photon_energy) * p["speckle_penalty"]
    return {
        "A_beam_footprint": A_beam,
        "P_intercepted": P_intercept,
        "P_received": P_r,
        "SNR": SNR,
        "detectable": SNR > p["snr_threshold"],
    }


# ----------------------------------------------------------------------
# Range / Doppler / Cross-range resolution
# ----------------------------------------------------------------------
def range_resolution(p=None):
    if p is None:
        p = DEFAULT_ACTIVE
    return C_LIGHT / (2 * p["B_signal"])


def doppler_resolution(T_int, p=None):
    if p is None:
        p = DEFAULT_ACTIVE
    dv = p["lam"] / (2 * T_int)
    return dv


def max_coherent_time(omega_perp_mag, L_body, p=None):
    """Upper bound on coherent integration time set by rotation-induced
    Doppler smearing. T_int_max ~ lam / (4 * |w_perp| * L_body)."""
    if p is None:
        p = DEFAULT_ACTIVE
    if omega_perp_mag <= 0 or L_body <= 0:
        return np.inf
    return p["lam"] / (4.0 * omega_perp_mag * L_body)


def cross_range_resolution(R, T_int, omega_perp_mag, p=None):
    """At range R, cross-range resolution = lam * R / (2 * T_int * |w_perp| * R) ... no.
    Standard ISAR result: cross-range resolution (m) = lam / (2 * d_theta)
    where d_theta = |w_perp| * T_int is the aspect-angle change during
    coherent integration. So:
        dx_cr = lam / (2 * |w_perp| * T_int)
    """
    if p is None:
        p = DEFAULT_ACTIVE
    if omega_perp_mag <= 0 or T_int <= 0:
        return np.inf
    return p["lam"] / (2.0 * omega_perp_mag * T_int)


# ----------------------------------------------------------------------
# Micro-Doppler signature
# ----------------------------------------------------------------------
def scattering_centers(obj):
    """Place a handful of scattering centers on the body to seed
    micro-Doppler simulation. Body frame; axis 3 = symmetry axis."""
    if obj.geometry == "cone":
        R, h = obj.dims["R"], obj.dims["h"]
        # apex at +h*0.75 along axis-3, base at -h*0.25 (CoM at origin)
        z_apex = 0.75 * h
        z_base = -0.25 * h
        pts = [
            np.array([0, 0, z_apex]),
            np.array([R, 0, z_base]),
            np.array([-R, 0, z_base]),
            np.array([0, R, z_base]),
            np.array([0, -R, z_base]),
            np.array([0.5 * R, 0, 0.5 * z_base]),
            np.array([-0.5 * R, 0, 0.5 * z_base]),
        ]
    elif obj.geometry == "sphere":
        r = obj.dims["r"]
        # 8 vertices of an octahedron + axis points
        pts = [
            np.array([r, 0, 0]), np.array([-r, 0, 0]),
            np.array([0, r, 0]), np.array([0, -r, 0]),
            np.array([0, 0, r]), np.array([0, 0, -r]),
            np.array([r/np.sqrt(2), r/np.sqrt(2), 0]),
            np.array([-r/np.sqrt(2), -r/np.sqrt(2), 0]),
        ]
    else:
        pts = [np.zeros(3)]
    return np.array(pts)


def micro_doppler_spectrum(obj, att_res, los_inertial, p=None,
                           n_window=512):
    """Simulate the Doppler spectrum from scattering centers tumbling
    with the body. Each center has inertial velocity = w_in x (R_BI @ r_body).
    Project onto LOS, accumulate histogram-like spectrum.

    Returns (freqs, spectrum, w_perp_mean) for diagnostics.
    """
    if p is None:
        p = DEFAULT_ACTIVE
    los = los_inertial / np.linalg.norm(los_inertial)
    pts_body = scattering_centers(obj)
    t = att_res["t"]
    N = t.size
    # for each time sample compute Doppler shift of each center
    v_los_history = np.zeros((pts_body.shape[0], N))
    w_perp_hist = np.zeros(N)
    for k in range(N):
        Rmat = quat_to_rotmat(att_res["q"][:, k])
        w_in = Rmat @ att_res["w"][:, k]
        w_par = np.dot(w_in, los)
        w_perp_hist[k] = np.sqrt(max(np.dot(w_in, w_in) - w_par**2, 0.0))
        for j, r_body in enumerate(pts_body):
            r_in = Rmat @ r_body
            v_pt = np.cross(w_in, r_in)
            v_los_history[j, k] = np.dot(v_pt, los)
    # Doppler shifts (Hz) for each center vs time
    fD = 2 * v_los_history / p["lam"]
    # build a coarse spectrum: histogram fD samples weighted equally
    fD_flat = fD.flatten()
    fD_max = np.max(np.abs(fD_flat)) * 1.2 + 1.0
    bins = np.linspace(-fD_max, fD_max, n_window + 1)
    spec, edges = np.histogram(fD_flat, bins=bins)
    freqs = 0.5 * (edges[:-1] + edges[1:])
    return {
        "freqs_Hz": freqs,
        "spectrum": spec,
        "fD_max": np.max(np.abs(fD_flat)),
        "w_perp_mean": w_perp_hist.mean(),
        "w_perp_max": w_perp_hist.max(),
        "fD_per_center": fD,
        "t": t,
    }


# ----------------------------------------------------------------------
# Range-Doppler image quality assessment
# ----------------------------------------------------------------------
def body_max_radius(obj):
    """Maximum scatterer radius from CoM (m). Sets the upper bound on
    rotation-induced Doppler bandwidth and on cross-range extent."""
    if obj.geometry == "cone":
        R, h = obj.dims["R"], obj.dims["h"]
        # CoM at h/4 from base, so apex is at 3h/4 along axis, off-axis = 0.
        # extreme: base rim has radius sqrt(R^2 + (h/4)^2)
        return float(np.sqrt(R**2 + (h/4)**2))
    elif obj.geometry == "sphere":
        return float(obj.dims["r"])
    return 0.5


def rrdi_image_quality(obj, att_res, los_inertial, R, p=None):
    """Full assessment.
    Outputs:
      - link-budget SNR (limited by minimum of user T_int and rotation-capped T_int)
      - range resolution
      - cross-range resolution
      - estimated tumbling rate from micro-Doppler bandwidth (with proper
        time-envelope and coefficient: w_perp = fD_max * lam / (2 * L_max))
      - resolved-image flag (SNR > threshold AND adequate resolution)
    """
    if p is None:
        p = DEFAULT_ACTIVE.copy()
    md = micro_doppler_spectrum(obj, att_res, los_inertial, p)
    w_perp = md["w_perp_mean"]
    L_max = body_max_radius(obj)
    T_int_max = max_coherent_time(w_perp, L_max, p)
    T_int_use = min(p["T_int"], T_int_max)
    p_eff = dict(p); p_eff["T_int"] = T_int_use

    A_proj = obj.area_proj_nominal
    lb = rrdi_link_budget(A_proj, R, p_eff)

    dR = range_resolution(p_eff)
    dx_cr = cross_range_resolution(R, T_int_use, w_perp, p_eff)

    # tumbling-rate estimator: w_perp_est = fD_max * lam / (2 * L_max)
    # (fD_max is from the worst-case scatterer at extreme radius L_max
    #  swinging tangent to LOS at some point in the observation window)
    fD_max = md["fD_max"]
    w_est = fD_max * p_eff["lam"] / (2.0 * L_max) if L_max > 0 else 0.0

    n_cr_bins = (2 * L_max / dx_cr) if dx_cr > 0 else 0.0
    image_ok = lb["detectable"] and (n_cr_bins >= 2.0)

    return {
        "T_int_used": T_int_use, "T_int_rotation_cap": T_int_max,
        "SNR": lb["SNR"], "detectable": lb["detectable"],
        "range_res_m": dR, "cross_range_res_m": dx_cr,
        "n_cross_range_bins": n_cr_bins,
        "L_max_body": L_max,
        "w_perp_true": w_perp, "w_perp_estimated": w_est,
        "fD_max_Hz": fD_max,
        "image_resolvable": image_ok,
        "micro_doppler": md,
    }


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon
    import attitude_dynamics as att

    R_range = 800e3   # 800 km slant range (DSS operational regime)
    los = np.array([1.0, 0.0, 0.0])
    # transverse-tilted initial orientation so spin axis isn't aligned with LOS
    ang = np.pi / 4
    q0 = np.array([np.cos(ang/2), 0, np.sin(ang/2), 0])
    dL = np.array([0.05, 0.0, 0.20])

    print(f"\nDSS-class RRDI link assessment at R = {R_range/1e3:.0f} km\n")
    for obj in (canonical_RV(), tier1_balloon()):
        w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
        att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 30), q0=q0)
        out = rrdi_image_quality(obj, att_res, los, R_range)
        print(f"=== {obj.name} ===")
        print(f"  spin (|w0|)              = {np.linalg.norm(w0):.4f} rad/s "
              f"= {np.linalg.norm(w0)*60/(2*np.pi):.2f} rpm")
        print(f"  w_perp (LOS-transverse)  = {out['w_perp_true']:.4f} rad/s")
        print(f"  rotation-cap T_int       = {out['T_int_rotation_cap']*1e3:.3f} ms")
        print(f"  T_int used               = {out['T_int_used']*1e3:.3f} ms")
        print(f"  link SNR                 = {out['SNR']:.1f}  "
              f"({'DETECT' if out['detectable'] else 'BELOW THRESHOLD'})")
        print(f"  range resolution         = {out['range_res_m']:.3f} m")
        print(f"  cross-range resolution   = {out['cross_range_res_m']:.3f} m")
        print(f"  # cross-range bins       = {out['n_cross_range_bins']:.1f}")
        print(f"  fD_max observed          = {out['fD_max_Hz']:.1f} Hz")
        print(f"  w_perp recovered         = {out['w_perp_estimated']:.4f} rad/s "
              f"(true {out['w_perp_true']:.4f})")
        print(f"  RRDI image resolvable    = {out['image_resolvable']}")
        print()
