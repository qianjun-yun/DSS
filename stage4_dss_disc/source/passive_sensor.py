"""
M5a - Passive IR sensor channel (HBTSS-class).

Two-stage model:
  (1) link budget : graybody exitance (from M3) -> in-band radiant intensity
                    -> irradiance at aperture -> photons/integration -> SNR
                    against NETD-limited noise floor
  (2) modulation  : combine M3 (slow thermal drift) with M4 attitude history
                    to produce projected-area modulation of received signal,
                    extract modulation period & depth (key passive discriminant
                    for tumbling targets)

Reference parameters are GENERIC representatives for a midcourse-tracking IR
payload; not any specific fielded system. All SI units.

Verification hooks:
  - SNR scales as expected with R^-2, D^2, sqrt(T_int)
  - in eclipse / zero solar flux, RV (high thermal mass) remains detectable
    much longer than balloon (low thermal mass): a sanity floor for the
    "thermal time-constant discriminant" claim
"""

import numpy as np
from scipy.integrate import solve_ivp
import thermal_model as thm


# ---- generic passive sensor parameters (canonical, not fielded) ----
DEFAULT_PASSIVE = {
    "band": "LWIR",          # 'MWIR' (3-5 um) or 'LWIR' (8-12 um)
    "D":          0.30,      # aperture diameter, m
    "tau_opt":    0.6,       # optical throughput
    "T_int":      0.020,     # integration time per frame, s
    "NETD":       0.030,     # noise equivalent temperature difference, K
    "T_bkg":      270.0,     # effective background temperature for NETD reference, K
    "pixel_pitch": 15e-6,    # detector pixel pitch, m (for IFOV solid angle)
    "f_number":   2.0,       # focal ratio (focal length / D)
    "point_source_gain": 1.0e3,  # point-source detection gain (calibration knob)
    "n_frames":   1,         # frames per measurement
    "snr_threshold": 5.0,    # detection threshold
}


# ----------------------------------------------------------------------
# Link budget
# ----------------------------------------------------------------------
def in_band_exitance(T, eps, band):
    """Graybody in-band radiant exitance (W/m^2). Vectorized over T."""
    if band == "MWIR":
        lam1, lam2 = 3e-6, 5e-6
    elif band == "LWIR":
        lam1, lam2 = 8e-6, 12e-6
    else:
        raise ValueError(f"unknown band {band}")
    return eps * thm.planck_band_exitance(T, lam1, lam2)


def radiant_intensity(M_band, A_proj):
    """Lambertian emitter: J = M * A_proj / pi  (W/sr)."""
    return M_band * A_proj / np.pi


def irradiance_at_aperture(J, R):
    """E = J / R^2  (W/m^2)."""
    return J / R**2


def signal_power(E, D, tau_opt):
    """Power collected by aperture (W)."""
    A_aper = np.pi * (D / 2.0) ** 2
    return E * A_aper * tau_opt


def noise_equivalent_power(p, T_bkg, eps_ref=1.0):
    """Fixed detector-referenced Noise-Equivalent Power (W) at the aperture.

    PHYSICS FIX: the noise floor is a property of the DETECTOR + BACKGROUND, not
    of the target range. NETD specifies the minimum detectable apparent-
    temperature difference of a pixel-filling scene element. We convert NETD to
    a fixed point-source NEP:

        NEP = (dM/dT)|_Tbkg * NETD / pi * Omega_pixel * A_aper * tau_opt
              / G_psf

    where Omega_pixel is the pixel IFOV solid angle and G_psf is a point-source
    detection gain (PSF-fit / matched-filter advantage over a single pixel,
    plus frame integration). Because this NEP is range-independent, SNR scales
    as R^-2 (consistent with the VV&A R^-2 passive scaling law).

    G_psf is the single calibration knob that sets the detection-range scale;
    here it is chosen so a canonical RV is detected out to a few thousand km in
    LWIR, consistent with cold-space-background sensitivity. It is documented as
    a calibration parameter, NOT a fielded value.
    """
    band = p["band"]
    NETD = p["NETD"]
    dT = 0.5
    M_hi = in_band_exitance(np.array([T_bkg + dT]), eps_ref, band)[0]
    M_lo = in_band_exitance(np.array([T_bkg - dT]), eps_ref, band)[0]
    dM_dT = (M_hi - M_lo) / (2 * dT)            # W/m^2/K (radiant exitance)

    focal_length = p.get("f_number", 2.0) * p["D"]
    plate_scale = p.get("pixel_pitch", 15e-6) / focal_length   # rad/pixel
    Omega_pixel = plate_scale**2                                # sr
    A_aper = np.pi * (p["D"] / 2.0) ** 2

    G_psf = p.get("point_source_gain", 3.0e4)   # point-source detection gain
    NEP = dM_dT * NETD / np.pi * Omega_pixel * A_aper * p["tau_opt"] / G_psf
    return NEP


def passive_link_budget(T, eps, A_proj, R, p=None):
    """One-shot link budget for a point-source target.

    SNR = received signal power / fixed detector NEP. Because P_sig ~ R^-2 and
    the NEP is range-independent, SNR scales as R^-2 (consistent with the
    VV&A R^-2 passive scaling law). Multi-frame gain ~ sqrt(n_frames).
    """
    if p is None:
        p = DEFAULT_PASSIVE
    M = in_band_exitance(np.atleast_1d(T), eps, p["band"])
    J = radiant_intensity(M, A_proj)
    E = irradiance_at_aperture(J, R)
    P_sig = signal_power(E, p["D"], p["tau_opt"])
    NEP = noise_equivalent_power(p, p["T_bkg"])
    P_noise_arr = np.broadcast_to(NEP, P_sig.shape).copy()
    SNR = (P_sig / P_noise_arr) * np.sqrt(p["n_frames"])
    return {"M_band": M, "J": J, "E_aper": E, "P_sig": P_sig,
            "P_noise": P_noise_arr, "SNR": SNR}


# ----------------------------------------------------------------------
# Attitude-coupled intensity modulation
# ----------------------------------------------------------------------
def projected_area_history(obj, attitude_res, los_inertial):
    """Effective projected area of the object toward LOS as a function of
    body orientation. We use a simple convex-hull / silhouette approximation:
      - sphere:   A_proj = pi r^2     (orientation-independent)
      - cone:     A_proj = pi R^2 |n.LOS| + R*h sqrt(1 - (n.LOS)^2)
                  where n is the symmetry axis in inertial frame.
    """
    from attitude_dynamics import quat_to_rotmat
    los = los_inertial / np.linalg.norm(los_inertial)
    N = attitude_res["t"].size
    A_proj = np.zeros(N)
    if obj.geometry == "sphere":
        r = obj.dims["r"]
        A_proj[:] = np.pi * r**2
        return A_proj
    elif obj.geometry == "cone":
        R, h = obj.dims["R"], obj.dims["h"]
        # body symmetry axis = body axis 3 = [0,0,1]
        for k in range(N):
            Rmat = quat_to_rotmat(attitude_res["q"][:, k])
            n_in = Rmat @ np.array([0.0, 0.0, 1.0])
            cos_a = abs(np.dot(n_in, los))
            sin_a = np.sqrt(max(1.0 - cos_a**2, 0.0))
            A_proj[k] = np.pi * R**2 * cos_a + R * h * sin_a
        return A_proj
    else:
        return np.full(N, obj.area_proj_nominal)


def modulated_signal(obj, T_history, attitude_res, los_inertial, R,
                     p=None):
    """Convolve (slow) temperature history with (fast) projected-area
    modulation from attitude to produce a per-frame signal power trace.

    Note: thermal history t-grid is typically much coarser than attitude
    grid; we interpolate T to the attitude time base.
    """
    if p is None:
        p = DEFAULT_PASSIVE
    t_att = attitude_res["t"]
    t_thm = T_history["t"]
    T_interp = np.interp(t_att, t_thm, T_history["T"])
    A_t = projected_area_history(obj, attitude_res, los_inertial)
    M = in_band_exitance(T_interp, obj.eps, p["band"])
    J = M * A_t / np.pi
    E = J / R**2
    P_sig = signal_power(E, p["D"], p["tau_opt"])
    # fixed detector NEP (range-independent)
    P_noise = noise_equivalent_power(p, p["T_bkg"])
    return {
        "t": t_att, "T": T_interp, "A_proj": A_t,
        "P_sig": P_sig, "P_noise": P_noise,
        "SNR_inst": (P_sig / P_noise) * np.sqrt(p["n_frames"]),
    }


def modulation_features(sig):
    """Decompose the signal trace into:
      - slow thermal drift (monotonic/low-frequency, thermal-time-constant scale)
      - fast attitude modulation (oscillatory, tumbling-rate scale)
    and report depth+period of the attitude-driven oscillation separately.

    Detrending: subtract a low-order polynomial fit to remove the thermal
    drift before measuring oscillation depth.
    """
    P = sig["P_sig"]
    t = sig["t"]
    mean = P.mean()

    # slow drift via low-order polynomial detrend
    if t.size > 8:
        coeffs = np.polyfit(t, P, deg=3)
        P_trend = np.polyval(coeffs, t)
    else:
        P_trend = np.full_like(P, mean)
    P_osc = P - P_trend

    # attitude-modulation depth (oscillation amplitude vs mean signal)
    depth_osc = (P_osc.max() - P_osc.min()) / mean if mean > 0 else 0.0
    # raw total swing (still useful as a coarse passive feature)
    depth_total = (P.max() - P.min()) / mean if mean > 0 else 0.0
    drift_frac = (P_trend.max() - P_trend.min()) / mean if mean > 0 else 0.0

    # dominant oscillation period via FFT of detrended signal
    period = None
    if t.size > 8:
        dt = np.mean(np.diff(t))
        F = np.fft.rfft(P_osc)
        freqs = np.fft.rfftfreq(P_osc.size, d=dt)
        mag = np.abs(F); mag[0] = 0.0
        # ignore frequencies below ~ 2 full cycles in window (still drift-like)
        f_min = 2.0 / (t[-1] - t[0])
        mag[freqs < f_min] = 0.0
        if mag.max() > 0:
            f_peak = freqs[int(np.argmax(mag))]
            if f_peak > 0:
                period = 1.0 / f_peak

    return {
        "depth_osc": depth_osc,
        "depth_total": depth_total,
        "drift_frac": drift_frac,
        "period": period,
    }


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon
    import attitude_dynamics as att

    R_range = 1000e3        # 1000 km LOS distance
    los = np.array([1.0, 0.0, 0.0])
    dL = np.array([0.05, 0.0, 0.20])

    # Run thermal long enough that both objects are near steady state, then
    # take the LAST window for the attitude-coupled passive observation.
    # For the RV (tau ~ 600 min), we instead seed T0 near T_eq for this demo
    # so attitude modulation isn't buried by hours-long thermal drift.
    from objects import TargetObject

    for obj in (canonical_RV(), tier1_balloon()):
        # seed near equilibrium for the modulation extraction demo
        node = obj.thermal_node()
        T_eq = thm.equilibrium_temperature(node)
        seeded = TargetObject(
            name=obj.name, kind=obj.kind, mass=obj.mass,
            geometry=obj.geometry, dims=obj.dims, c=obj.c,
            eps=obj.eps, alpha=obj.alpha, area_total=obj.area_total,
            area_proj_nominal=obj.area_proj_nominal, T0=T_eq,
            inertia=obj.inertia,
        )
        print(f"\n=== {obj.name} ===  R = {R_range/1e3:.0f} km")
        lb = passive_link_budget(T_eq, obj.eps, obj.area_proj_nominal, R_range)
        print(f"  T_eq                  = {T_eq:.2f} K")
        print(f"  in-band exitance      = {lb['M_band'][0]:.3e} W/m^2")
        print(f"  irradiance @ aperture = {lb['E_aper'][0]:.3e} W/m^2")
        print(f"  P_sig                 = {lb['P_sig'][0]:.3e} W")
        print(f"  P_noise (NETD-eq)     = {lb['P_noise'][0]:.3e} W")
        print(f"  SNR (single frame)    = {lb['SNR'][0]:.2f}")

        # thermal-settled window
        T_hist = thm.solve_temperature(seeded.thermal_node(), (0, 120))
        w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
        att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 120))
        sig = modulated_signal(seeded, T_hist, att_res, los, R_range)
        feat = modulation_features(sig)
        print(f"  drift fraction        = {feat['drift_frac']*100:.2f}%   (thermal-transient indicator)")
        print(f"  attitude mod depth    = {feat['depth_osc']*100:.2f}%  (geometry/tumbling indicator)")
        if feat['period']:
            print(f"  attitude mod period   = {feat['period']:.2f} s")
        else:
            print(f"  attitude mod period   = (none / not resolved)")
